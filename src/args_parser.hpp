#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace frien {

    struct CLArgsParser {
        struct Arg {
            std::string_view name;
            std::string_view description;
        };

        struct Option {
            std::string_view name;
            std::string_view description;
            std::optional<std::string_view> default_ = std::nullopt;
        };

        std::vector<Arg> added_args;
        std::vector<Option> added_options;

        auto _contain(auto&& r, auto key) -> bool
        {
            for (const auto& it : r) {
                if (it == key) {
                    return true;
                }
            }
            return false;
        }

        auto parse(int argc, char** argv)
            -> std::unordered_map<std::string_view, std::string_view>
        {
            auto res = std::unordered_map<std::string_view, std::string_view>();
            size_t current_arg = 0;

            for (const auto& option : this->added_options) {
                if (option.default_ != std::nullopt) {
                    res.insert_or_assign(option.name, option.default_.value());
                }
            }

            const auto option_names =
                this->added_options |
                std::ranges::views::transform(+[](const Option& it) {
                    return it.name;
                });

            for (int i = 1; i < argc; i++) {
                const auto current = std::string_view(argv[i]);
                if (current.starts_with("--")) {
                    auto splitted = current.find("=");

                    const auto key = current.substr(2, splitted - 2);
                    const auto value = splitted == std::string_view::npos
                                           ? std::string_view{}
                                           : current.substr(splitted + 1);

                    if (key == "help") {
                        this->print_help();
                        exit(0);
                    }

                    if (not this->_contain(option_names, key)) {
                        this->print_help();
                        throw std::runtime_error(
                            std::string("Invalid option: ") + key.data()
                        );
                    }

                    res.insert_or_assign(key, value);
                } else {
                    res.insert_or_assign(
                        this->added_args[current_arg].name, current
                    );
                    current_arg += 1;
                }
            }

            if (this->added_args.size() != current_arg) {
                this->print_help();
                throw std::runtime_error(
                    "Unexpected number of argument, check help"
                );
            }
            return res;
        };

        auto addArg(Arg arg) -> void { this->added_args.push_back(arg); }

        auto addOption(Option option) -> void
        {
            this->added_options.push_back(option);
        }

        auto print_help() -> void
        {
            std::cout << "Usage: ";
            for (const auto& arg : this->added_args) {
                std::cout << arg.name << " ";
            }
            std::cout << "[...options]\n\n";

            if (!this->added_args.empty()) {
                std::cout << "Arguments:\n";
                for (const auto& arg : this->added_args) {
                    std::cout << "  " << arg.name << ": " << arg.description
                              << "\n";
                }
                std::cout << "\n";
            }

            if (!this->added_options.empty()) {
                std::cout << "Options:\n";
                for (const auto& opt : this->added_options) {
                    std::cout << "  --" << opt.name;
                    if (opt.default_) {
                        std::cout << " (default: " << *opt.default_ << ")";
                    }
                    std::cout << ": " << opt.description << "\n";
                }
            }
        }
    };
}  // namespace frien
