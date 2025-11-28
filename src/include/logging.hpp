#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <mutex>
#include <source_location>
#include <string>
#include <string_view>

#define LogDebug(fmt, ...)                                              \
    Logger::Debug(                                                      \
        std::source_location::current(), fmt __VA_OPT__(, ) __VA_ARGS__ \
    )
#define LogInfo(fmt, ...)                                               \
    Logger::Info(                                                       \
        std::source_location::current(), fmt __VA_OPT__(, ) __VA_ARGS__ \
    )
#define LogWarn(fmt, ...)                                               \
    Logger::Warn(                                                       \
        std::source_location::current(), fmt __VA_OPT__(, ) __VA_ARGS__ \
    )
#define LogError(fmt, ...)                                              \
    Logger::Error(                                                      \
        std::source_location::current(), fmt __VA_OPT__(, ) __VA_ARGS__ \
    )
#define LogCritical(fmt, ...)                                           \
    Logger::Critical(                                                   \
        std::source_location::current(), fmt __VA_OPT__(, ) __VA_ARGS__ \
    )

/**
 * @brief Log Level Enum
 */
enum class LogLevel : uint8_t { DEBUG, INFO, WARNING, ERROR, CRITICAL };

/**
 * @brief A C++20 Static Logger class.
 * * Usage:
 * Logger::Init("application.log");
 * Logger::Info("Hello, {}!", "World");
 */
class Logger {
   public:
    /**
     * @brief Initialize the logger.
     * @param filename Path to the log file.
     * @param outputConsole Whether to output to std::cout as well.
     */
    static void Init(
        const std::filesystem::path& filename, bool outputConsole = true
    )
    {
        GetInstance().openLogFile(filename);
        GetInstance().m_consoleOutput = outputConsole;
    }

    /**
     * @brief Set the minimum logging level.
     */
    static void SetLogLevel(LogLevel level)
    {
        GetInstance().m_minLevel = level;
    }

    // -------------------------------------------------------------------------
    // Public Logging Methods
    // We use std::format_string to enable compile-time format string checks.
    // We uses std::source_location::current() as a default argument to capture
    // call site.
    // -------------------------------------------------------------------------

    template <typename... Args>
    static void Debug(

        const std::source_location& loc,
        std::format_string<Args...> fmt,
        Args&&... args
    )
    {
        Log(LogLevel::DEBUG, loc, fmt, std::forward<Args>(args)...);
    }

    template <typename... Args>
    static void Info(
        const std::source_location& loc,
        std::format_string<Args...> fmt,
        Args&&... args
    )
    {
        Log(LogLevel::INFO, loc, fmt, std::forward<Args>(args)...);
    }

    template <typename... Args>
    static void Warn(
        const std::source_location& loc,
        std::format_string<Args...> fmt,
        Args&&... args
    )
    {
        Log(LogLevel::WARNING, loc, fmt, std::forward<Args>(args)...);
    }

    template <typename... Args>
    static void Error(

        const std::source_location& loc,
        std::format_string<Args...> fmt,
        Args&&... args
    )
    {
        Log(LogLevel::ERROR, loc, fmt, std::forward<Args>(args)...);
    }

    template <typename... Args>
    static void Critical(

        const std::source_location& loc,
        std::format_string<Args...> fmt,
        Args&&... args
    )
    {
        Log(LogLevel::CRITICAL, loc, fmt, std::forward<Args>(args)...);
    }

   private:
    // Private Constructor for Singleton Pattern
    Logger() = default;

    // Destructor closes the file automatically
    ~Logger()
    {
        if (m_logFile.is_open()) {
            m_logFile.close();
        }
    }

    // Internal state
    std::mutex m_mutex;
    std::ofstream m_logFile;
    bool m_consoleOutput = true;
    LogLevel m_minLevel = LogLevel::DEBUG;

    // Singleton Accessor
    static auto GetInstance() -> Logger&
    {
        static Logger instance;
        return instance;
    }

    void openLogFile(const std::filesystem::path& path)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_logFile.open(path, std::ios::out | std::ios::app);
        if (!m_logFile.is_open()) {
            std::cerr << "[Logger] Failed to open log file: " << path
                      << std::endl;
        }
    }

    // -------------------------------------------------------------------------
    // Internal Log Driver
    // -------------------------------------------------------------------------
    template <typename... Args>
    static void Log(
        LogLevel level,
        const std::source_location& loc,
        std::format_string<Args...> fmt,
        Args&&... args
    )
    {
        auto& instance = GetInstance();

        // Early exit if level is too low, atomic read would be better for high
        // per, but for simple logging this suffices.
        if (level < instance.m_minLevel) {
            return;
        }

        // 1. Get Time
        auto const now = std::chrono::system_clock::now();
        // std::chrono::format requires C++20.
        // Note: Some compilers (GCC < 13) might have partial support for chrono
        // formatting. We fall back to a manual formatting if needed, but here
        // we assume full C++20 support.
        auto time_str = std::format(
            "{:%Y-%m-%d %H:%M:%S}", floor<std::chrono::seconds>(now)
        );

        // 2. Format Message
        std::string user_msg = std::format(fmt, std::forward<Args>(args)...);

        // 3. Prepare Metadata (Level Name, Colors, File/Line)
        std::string_view level_str;
        std::string_view color_code;

        switch (level) {
            case LogLevel::DEBUG:
                level_str = "DEBUG";
                color_code = "\033[36m";
                break;  // Cyan
            case LogLevel::INFO:
                level_str = "INFO ";
                color_code = "\033[32m";
                break;  // Green
            case LogLevel::WARNING:
                level_str = "WARN ";
                color_code = "\033[33m";
                break;  // Yellow
            case LogLevel::ERROR:
                level_str = "ERROR";
                color_code = "\033[31m";
                break;  // Red
            case LogLevel::CRITICAL:
                level_str = "CRIT ";
                color_code = "\033[1;41;37m";
                break;  // Bold Red bg
        }
        const std::string_view reset_code = "\033[0m";

        // 4. Compose Final Strings
        // File format: [Date Time] [Level] [File:Line] Message
        std::string file_log_line = std::format(
            "[{}] [{}] [{}:{}] {}\n",
            time_str,
            level_str,
            loc.file_name(),
            loc.line(),
            user_msg
        );

        // Console format: [Date Time] [ColoredLevel] Message (Simplified for
        // readability)
        std::string console_log_line = std::format(
            "[{}] [{}{}{}] [{}:{}] {}\n",
            time_str,
            color_code,
            level_str,
            reset_code,
            loc.file_name(),
            loc.line(),
            user_msg
        );

        // 5. Thread-Safe Output
        {
            std::lock_guard<std::mutex> lock(instance.m_mutex);

            if (instance.m_consoleOutput) {
                std::cout << console_log_line;
            }

            if (instance.m_logFile.is_open()) {
                instance.m_logFile << file_log_line;
                instance.m_logFile.flush();  // Ensure data hits disk
            }
        }
    }
};
