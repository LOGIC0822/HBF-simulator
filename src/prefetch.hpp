#pragma once

#include "memory.hpp"

#include <algorithm>
#include <array>
#include <deque>
#include <stdexcept>
#include <utility>

namespace hbf_hybrid {

// 上层用执行进度标记候选页的使用点。队列只负责相应路线的准入。
class PrefetchScheduler {
public:
    explicit PrefetchScheduler(Memory& memory) : memory_(memory) {}
    PrefetchScheduler(const PrefetchScheduler&) = delete;
    PrefetchScheduler& operator=(const PrefetchScheduler&) = delete;
    ~PrefetchScheduler() {
        if (watching_) memory_.set_resource_wakeup({});
    }

    void set_limit(unsigned limit) {
        if (limit_ || !limit) throw std::invalid_argument("Invalid prefetch queue limit");
        limit_ = limit;
    }

    void submit(Route route, std::vector<Address> pages, std::uint64_t use_at) {
        if (!limit_ || route == Route::hbm || pages.empty() ||
            std::any_of(pages.begin(), pages.end(), [](Address page) { return page % page_bytes != 0; })) {
            throw std::invalid_argument("Invalid prefetch job");
        }
        auto& queue = queues_[route == Route::direct];
        const auto insert_at = std::upper_bound(queue.begin(), queue.end(), use_at,
            [](auto use, const Job& job) { return use < job.use_at; });
        queue.insert(insert_at, Job{std::move(pages), use_at, next_order_++, 0});
        pump();
    }

    void advance(std::uint64_t progress) {
        for (auto& queue : queues_)
            while (!queue.empty() && queue.front().use_at <= progress) drop(queue);
        pump();
    }

    void clear() {
        for (auto& queue : queues_)
            while (!queue.empty()) drop(queue);
        watch_resources(false);
    }

    std::uint64_t present() const { return present_; }
    std::uint64_t unissued() const { return unissued_; }
    std::uint64_t blocked() const { return blocked_; }

private:
    struct Job {
        std::vector<Address> pages;
        std::uint64_t use_at;
        std::uint64_t order;
        std::size_t next;
    };

    void drop(std::deque<Job>& queue) {
        unissued_ += queue.front().pages.size() - queue.front().next;
        queue.pop_front();
    }

    void pump() {
        if (pumping_) return;
        pumping_ = true;
        std::array<bool, 2> blocked{};
        while (in_flight_ < limit_) {
            std::optional<unsigned> selected;
            for (unsigned lane = 0; lane < queues_.size(); ++lane) {
                if (blocked[lane] || queues_[lane].empty()) continue;
                const auto& a = queues_[lane].front();
                if (selected) {
                    const auto& b = queues_[*selected].front();
                    if (std::pair{a.use_at, a.order} >= std::pair{b.use_at, b.order}) continue;
                }
                selected = lane;
            }
            if (!selected) break;
            auto& queue = queues_[*selected];
            auto& job = queue.front();
            const auto route = *selected == 0 ? Route::staged : Route::direct;
            const auto status = memory_.try_prefetch(route, job.pages[job.next],
                [this, alive = std::weak_ptr<int>(alive_)](Time, bool) {
                if (alive.expired()) return;
                --in_flight_;
                pump();
            });
            if (status == Prefetch::blocked) {
                ++blocked_;
                blocked[*selected] = true;
                continue;
            }
            if (status == Prefetch::issued) ++in_flight_;
            else ++present_;
            if (++job.next == job.pages.size()) queue.pop_front();
        }
        pumping_ = false;
        // 配额已用完时，已准入页的完成回调会重新尝试；队列空闲时也不需要资源通知。
        watch_resources(in_flight_ < limit_ && (!queues_[0].empty() || !queues_[1].empty()));
    }

    void watch_resources(bool enable) {
        if (watching_ == enable) return;
        watching_ = enable;
        if (enable) memory_.set_resource_wakeup([this] { pump(); });
        else memory_.set_resource_wakeup({});
    }

    Memory& memory_;
    std::shared_ptr<int> alive_ = std::make_shared<int>(0);
    std::array<std::deque<Job>, 2> queues_;
    unsigned limit_ = 0;
    unsigned in_flight_ = 0;
    bool pumping_ = false;
    bool watching_ = false;
    std::uint64_t next_order_ = 0;
    std::uint64_t present_ = 0;
    std::uint64_t unissued_ = 0;
    std::uint64_t blocked_ = 0;
};

}  // namespace hbf_hybrid
