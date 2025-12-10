const std = @import("std");
const zcc = @import("compile_commands");

pub fn build(b: *std.Build) !void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const version = b.option(usize, "version", "Version to build") orelse 0;
    const cdb = b.option(bool, "cdb", "Run cdb") orelse false;
    const cuda_arch = b.option([]const u8, "cuda-arch", "cuda version e.g. sm_75") orelse "native";

    const run_step = b.step("run", "Run the app");
    const clean_step = b.step("clean", "Clean cache");
    clean_step.dependOn(&b.addRemoveDirTree(b.path(b.cache_root.path.?)).step);

    const fmt_step = b.step("fmt", "Run clang format");
    const clang_fmt = b.addSystemCommand(&.{ "sh", "-c", "find . -not -path '*/.*' -type f -iname '*.hpp' -o -type f -iname '*.cpp' -o -type f -iname '*.cu' | xargs clang-format -i" });
    fmt_step.dependOn(&clang_fmt.step);

    var files_to_compile = try get_file_to_compile(b, version);

    defer {
        for (files_to_compile.items) |file| {
            b.allocator.free(file);
        }
        files_to_compile.deinit(b.allocator);
    }

    if (b.verbose) {
        std.debug.print("Building version: {}\n", .{version});
    }

    var exe = b.addExecutable(.{
        .name = "Final",
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .link_libcpp = true,
        }),
    });
    exe.addIncludePath(b.path("src/include"));

    b.getInstallStep().dependOn(&exe.step);
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| {
        run_cmd.addArgs(args);
    }
    run_step.dependOn(&run_cmd.step);

    _ = zcc.createStep(b, "cdb", try b.allocator.dupe(*std.Build.Step.Compile, &.{exe}));

    // exe.root_module.addIncludePath(b.path("src/include"));
    exe.root_module.addLibraryPath(
        .{ .cwd_relative = "/usr/local/cuda/lib64" },
    );
    const system_libs = [_][]const u8{
        "cuda",
        "cudart_static",
        "cudadevrt",
        "rt",
        "dl",
        "pthread",
    };
    for (system_libs) |lib| {
        exe.root_module.linkSystemLibrary(lib, .{
            .needed = true,
            .preferred_link_mode = .static,
        });
    // }

    for (files_to_compile.items) |file| {
        if (b.verbose) {
            std.debug.print("Added: {s}\n", .{file});
        }
        if (std.mem.endsWith(u8, file, ".c")) {
            exe.root_module.addCSourceFile(.{
                .file = b.path(file),
                .flags = &.{"-std=c17"},
                .language = .c,
            });
        }
        if (std.mem.endsWith(u8, file, ".cpp")) {
            exe.root_module.addCSourceFile(.{
                .file = b.path(file),
                .flags = &.{ "-std=c++23", "-stdlib=libstdc++" },
                .language = .cpp,
            });
        }
        if (std.mem.endsWith(u8, file, ".cu")) {
            if (b.verbose) {
                std.debug.print("Added an cu file: {s}\n", .{file});
            }
            if (cdb) {
                exe.root_module.addCSourceFile(.{
                    .file = b.path(file),
                    .flags = &.{ "-std=c++23", "-stdlib=libstdc++", "--cuda-gpu-arch=sm_75" },
                    .language = .cpp,
                });
            }
            const nvcc = b.addSystemCommand(&.{"nvcc"});
            nvcc.addFileArg(b.path(file));
            if (optimize != .Debug) {
                nvcc.addArg("-O2");
            } else {
                nvcc.addArgs(&.{ "-g", "-G" });
            }
            nvcc.addArgs(&.{
                try std.fmt.allocPrint(b.allocator, "-arch={s}", .{cuda_arch}),
                "-c", // Compile only
                "-Xcompiler",
                "-fPIC",
                "--std=c++20",
                "-Isrc/include",
                "-o",
            });

            const nvcc_output = nvcc.addOutputFileArg(b.pathJoin(&.{ file, ".o" }));
            exe.addObjectFile(nvcc_output);

            exe.step.dependOn(&nvcc.step);
        }
    }
}

const kernel_version_str: []const u8 = "kernel/v";
fn parse_version(path: []const u8) usize {
    if (std.mem.startsWith(u8, path, kernel_version_str)) {
        var split_iter = std.mem.splitSequence(u8, path, "/");
        // Skip the "kernel/"
        std.debug.assert(split_iter.next() != null);
        const version_str = split_iter.next().?[1..];
        const version = std.fmt.parseInt(usize, version_str, 10) catch 0;
        return version;
    } else {
        return 0;
    }
}

fn get_file_to_compile(
    b: *std.Build,
    src_ver: usize,
) !std.ArrayListUnmanaged([]const u8) {
    var res = std.ArrayListUnmanaged([]const u8){};
    var dir = try std.fs.cwd().openDir(
        "src",
        .{ .iterate = true },
    );

    var kernel_source_files = std.StringHashMap(usize).init(b.allocator); // File -> version
    defer {
        var iter = kernel_source_files.iterator();
        while (iter.next()) |kv| {
            b.allocator.free(kv.key_ptr.*);
        }
        kernel_source_files.deinit();
    }

    var walker = try dir.walk(b.allocator);
    defer walker.deinit();

    const allowed_exts = [_][]const u8{ ".cpp", ".c", ".cu" };

    while (try walker.next()) |entry| {
        const ext = std.fs.path.extension(entry.basename);
        const include_file = for (allowed_exts) |e| {
            if (std.mem.eql(u8, ext, e))
                break true;
        } else false;

        if (include_file) {
            if (std.mem.startsWith(u8, entry.path, "kernel")) {
                const version = parse_version(entry.path);
                const start_part_wo_kernel_version = std.mem.indexOf(u8, entry.path[kernel_version_str.len..], "/").? + kernel_version_str.len;
                const path_wo_ver = b.dupe(entry.path[start_part_wo_kernel_version..]);
                if (version <= src_ver) {
                    const current_version = kernel_source_files.get(path_wo_ver);
                    if (current_version) |v| {
                        if (v < version) {
                            try kernel_source_files.put(path_wo_ver, version);
                        }
                    } else {
                        try kernel_source_files.put(path_wo_ver, version);
                    }
                }
            } else {
                try res.append(b.allocator, b.pathJoin(&.{ "src", entry.path }));
            }
        }
    }

    // Merge all of them back in
    var iter = kernel_source_files.iterator();
    while (iter.next()) |kv| {
        try res.append(b.allocator, try std.fmt.allocPrint(b.allocator, "src/kernel/v{}{s}", .{ kv.value_ptr.*, kv.key_ptr.* }));
    }

    return res;
}
