#pragma once

#include <charconv>
#include <chrono>
#include <functional>
#include <iterator>
#include <ranges>
#include <sstream>

#include "logging.hpp"

#define ASSERT_RANGE(r_a_, r_b_)                                             \
    do {                                                                     \
        const auto& r_a = r_a_;                                              \
        const auto& r_b = r_b_;                                              \
        if (!frien::equalRange(r_a, r_b)) {                                  \
            LogCritical(                                                     \
                "{} != {}", frien::formatRange(r_a), frien::formatRange(r_b) \
            );                                                               \
            assert(false);                                                   \
        }                                                                    \
    } while (0)

namespace frien {
    template <typename R, typename V>
    concept RangeOf =
        std::ranges::range<R> && std::same_as<std::ranges::range_value_t<R>, V>;

    template <class Range>
    auto formatRange(const Range& range) -> std::string
    {
        auto res = std::stringstream();
        res << "{ ";
        for (const auto& it : range) {
            res << it << " ";
        }
        res << "}";
        return res.str();
    }

    template <class R1, class R2>
    auto equalRange(const R1& r_a, const R2& r_b) -> bool
    {
        size_t r_a_size = r_a.size();
        if (r_a.size() != r_b.size()) {
            return false;
        }
        for (size_t i = 0; i < r_a_size; i++) {
            if (r_a[i] != r_b[i]) {
                return false;
            }
        }
        return true;
    }

    // clang-format off
    union Vec2 {
        struct { size_t x, y; };
        struct { size_t u, v; };
        struct { size_t width, height; };
        struct { size_t left, right; };
        size_t element[2];
    };

    // clang-format on

    template <std::integral T>
    auto to_int(std::ranges::forward_range auto num_str) -> std::optional<T>
    {
        auto res = T{};
        const auto [_, err] =
            std::from_chars(num_str.begin(), num_str.end(), res);
        if (err == std::errc{}) {
            return res;
        }
        return std::nullopt;
    }

    template <std::ranges::forward_range V>
    class chunk_view : public std::ranges::view_interface<chunk_view<V>> {
        // AI CODE
       private:
        V base_{};                                  // The underlying range
        std::ranges::range_difference_t<V> n_ = 0;  // The chunk size

        // --- Part 2: The iterator for chunk_view ---
        // This iterator moves from the start of one chunk to the next
        class Iterator {
           private:
            std::ranges::iterator_t<V> current_{};
            std::ranges::sentinel_t<V> end_{};
            std::ranges::range_difference_t<V> n_ = 0;

           public:
            // Iterator traits
            using iterator_concept = std::forward_iterator_tag;
            using difference_type = std::ranges::range_difference_t<V>;
            // The value_type is a *view* of the sub-chunk
            using value_type = decltype(std::ranges::views::take(
                std::ranges::subrange(current_, end_), n_
            ));

            Iterator() = default;

            Iterator(
                std::ranges::iterator_t<V> current,
                std::ranges::sentinel_t<V> end,
                std::ranges::range_difference_t<V> n
            )
                : current_(current), end_(end), n_(n)
            {
            }

            // *it: Return the current chunk
            value_type operator*() const
            {
                return std::ranges::views::take(
                    std::ranges::subrange(current_, end_), n_
                );
            }

            // ++it: Move to the next chunk
            Iterator& operator++()
            {
                std::ranges::advance(current_, n_, end_);
                return *this;
            }

            // it++
            Iterator operator++(int)
            {
                Iterator tmp = *this;
                ++*this;
                return tmp;
            }

            // it1 == it2
            bool operator==(const Iterator& other) const
            {
                return current_ == other.current_;
            }

            // it == end_sentinel
            bool operator==(std::default_sentinel_t) const
            {
                return current_ == end_;
            }
        };

       public:
        chunk_view() = default;

        chunk_view(V base, std::ranges::range_difference_t<V> n)
            : base_(std::move(base)), n_(n)
        {
        }

        auto begin()
        {
            return Iterator(
                std::ranges::begin(base_), std::ranges::end(base_), n_
            );
        }

        auto end() { return std::default_sentinel; }
    };

    // --- Part 3: The Range Adaptor Object ---
    // This struct and its overloads make the pipe syntax work.

    // A "binder" that holds the chunk size `n`
    template <class N>
    struct chunk_binder {
        N n;
    };

    // Overload 1: `chunk(n)` - This creates the binder
    template <class N>
    constexpr auto chunk(N n)
    {
        return chunk_binder<N>{n};
    }

    // Overload 2: `range | chunk(n)` - This is the pipe implementation
    template <std::ranges::viewable_range R, class N>
    constexpr auto operator|(R&& r, chunk_binder<N> binder)
    {
        return chunk_view(
            std::ranges::views::all(std::forward<R>(r)), binder.n
        );
    }

    // Overload 3: `chunk(range, n)` - This supports the functional syntax
    template <std::ranges::viewable_range R, class N>
    constexpr auto chunk(R&& r, N n)
    {
        return chunk_view(std::ranges::views::all(std::forward<R>(r)), n);
    }

    class ScopeTimer {
        // AI GENERATED
       private:
        std::chrono::high_resolution_clock::time_point start_time;
        std::function<void(std::chrono::milliseconds)> callback;

       public:
        explicit ScopeTimer(std::function<void(std::chrono::milliseconds)> cb)
            : start_time(std::chrono::high_resolution_clock::now()),
              callback(cb)
        {
        }

        ~ScopeTimer()
        {
            auto end_time = std::chrono::high_resolution_clock::now();
            auto duration =
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    end_time - start_time
                );
            callback(duration);
        }

        // Delete copy operations
        ScopeTimer(const ScopeTimer&) = delete;
        ScopeTimer& operator=(const ScopeTimer&) = delete;
    };

};  // namespace frien
