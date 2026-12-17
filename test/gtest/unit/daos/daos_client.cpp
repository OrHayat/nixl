/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <daos_event.h>
#include <daos_fs.h>

#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>

#include "backend/backend_aux.h"
#include "daos_client.h"

// Definitions in the test executable take precedence over libdaos and libdfs, so the
// real libdfs client runs here without a DAOS system.
namespace {

constexpr int kPollError = -1020;
constexpr int kAlways = -1;

struct fakeDaos {
    std::mutex mutex;
    std::deque<daos_event_t *> completed;
    int pollFailures = 0; // polls left to fail, or kAlways
    int failedPolls = 0;

    void
    reset() {
        std::lock_guard<std::mutex> lock(mutex);
        completed.clear();
        pollFailures = 0;
        failedPolls = 0;
    }

    void
    failPolls(int count) {
        std::lock_guard<std::mutex> lock(mutex);
        pollFailures = count;
    }

    int
    failed() {
        std::lock_guard<std::mutex> lock(mutex);
        return failedPolls;
    }
};

fakeDaos fake;

int
launch(daos_event_t *event) {
    std::lock_guard<std::mutex> lock(fake.mutex);
    event->ev_error = 0;
    fake.completed.push_back(event);
    return 0;
}

} // namespace

extern "C" {
int
dfs_init() {
    return 0;
}

int
dfs_fini() {
    return 0;
}

int
dfs_connect(const char *, const char *, const char *, int, dfs_attr_t *, dfs_t **dfs) {
    *dfs = reinterpret_cast<dfs_t *>(&fake);
    return 0;
}

int
dfs_disconnect(dfs_t *) {
    return 0;
}

int
dfs_open(dfs_t *,
         dfs_obj_t *,
         const char *,
         mode_t,
         int,
         daos_oclass_id_t,
         daos_size_t,
         const char *,
         dfs_obj_t **object) {
    *object = reinterpret_cast<dfs_obj_t *>(&fake);
    return 0;
}

int
dfs_release(dfs_obj_t *) {
    return 0;
}

int
dfs_write(dfs_t *, dfs_obj_t *, d_sg_list_t *, daos_off_t, daos_event_t *event) {
    return launch(event);
}

int
daos_eq_create(daos_handle_t *eq) {
    eq->cookie = 1;
    return 0;
}

int
daos_eq_destroy(daos_handle_t, int) {
    return 0;
}

int
daos_event_init(daos_event_t *, daos_handle_t, daos_event_t *) {
    return 0;
}

int
daos_event_fini(daos_event_t *) {
    return 0;
}

int
daos_eq_poll(daos_handle_t, int wait_running, int64_t, unsigned int count, daos_event_t **events) {
    std::lock_guard<std::mutex> lock(fake.mutex);
    // Like DAOS: with nothing running to wait for, return before any network progress.
    if (wait_running && fake.completed.empty()) {
        return 0;
    }
    if (fake.pollFailures != 0) {
        if (fake.pollFailures > 0) {
            --fake.pollFailures;
        }
        ++fake.failedPolls;
        return kPollError;
    }
    unsigned int returned = 0;
    while (returned < count && !fake.completed.empty()) {
        events[returned++] = fake.completed.front();
        fake.completed.pop_front();
    }
    return static_cast<int>(returned);
}
}

namespace {

constexpr int kNotCompleted = 1 << 20;

// The parameter selects progress threads (true) or caller-driven progress (false).
class DaosClientTest : public testing::TestWithParam<bool> {
protected:
    void
    SetUp() override {
        fake.reset();
        params_ = {{"pool", "pool"}, {"container", "container"}};
        init_.localAgent = "daos-test-agent";
        init_.type = "DAOS";
        init_.customParams = &params_;
        init_.enableProgTh = GetParam();
        init_.pthrDelay = 100;
        init_.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE;
        client_ = makeLibDfsClient(&init_);
        ASSERT_EQ(client_->open("object", true, object_), 0);
    }

    void
    TearDown() override {
        fake.failPolls(0);
        object_.reset();
        client_.reset();
    }

    int
    submit(std::atomic<int> &result) {
        result = kNotCompleted;
        return client_->submitWrite(object_,
                                    reinterpret_cast<uintptr_t>(buffer_.data()),
                                    buffer_.size(),
                                    0,
                                    [&result](int rc, size_t) { result = rc; });
    }

    template<typename predicate_t>
    bool
    progressUntil(predicate_t done) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!done()) {
            if (std::chrono::steady_clock::now() > deadline) {
                return false;
            }
            client_->progress();
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        return true;
    }

    int
    wait(std::atomic<int> &result) {
        progressUntil([&result] { return result != kNotCompleted; });
        return result;
    }

    nixl_b_params_t params_;
    nixlBackendInitParams init_;
    std::array<char, 8> buffer_{};
    std::shared_ptr<iDfsClient> client_;
    std::shared_ptr<iDfsObject> object_;
};

TEST_P(DaosClientTest, OnePollErrorFailsNoTransfer) {
    std::atomic<int> first;
    std::atomic<int> second;

    fake.failPolls(1);
    ASSERT_EQ(submit(first), 0);
    EXPECT_EQ(wait(first), 0);
    EXPECT_EQ(fake.failed(), 1);

    ASSERT_EQ(submit(second), 0);
    EXPECT_EQ(wait(second), 0);
}

TEST_P(DaosClientTest, LastingPollErrorFailsNewTransfersUntilItEnds) {
    std::atomic<int> in_flight;
    std::atomic<int> refused;
    std::atomic<int> after;

    fake.failPolls(kAlways);
    ASSERT_EQ(submit(in_flight), 0);
    ASSERT_TRUE(progressUntil([] { return fake.failed() > 0; }));

    ASSERT_EQ(submit(refused), 0);
    EXPECT_EQ(wait(refused), kPollError);
    // DAOS still owns its buffer, so it must not be reported as finished.
    EXPECT_EQ(in_flight, kNotCompleted);

    fake.failPolls(0);
    EXPECT_EQ(wait(in_flight), 0);
    ASSERT_EQ(submit(after), 0);
    EXPECT_EQ(wait(after), 0);
}

INSTANTIATE_TEST_SUITE_P(ProgressModes,
                         DaosClientTest,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool> &info) {
                             return info.param ? "ProgressThread" : "CallerDriven";
                         });

} // namespace
