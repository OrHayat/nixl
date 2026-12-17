/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "daos_backend.h"

namespace {

class MockDfsObject final : public iDfsObject {
public:
    MockDfsObject(std::string path, std::shared_ptr<std::atomic<size_t>> releases)
        : path(std::move(path)),
          releases_(std::move(releases)) {}

    ~MockDfsObject() override {
        releases_->fetch_add(1, std::memory_order_relaxed);
    }

    std::string path;

private:
    std::shared_ptr<std::atomic<size_t>> releases_;
};

class MockDfsClient final : public iDfsClient {
public:
    int
    open(std::string_view path, bool write, std::shared_ptr<iDfsObject> &object) override {
        std::lock_guard<std::mutex> lock(mutex_);
        const std::string key(path);
        if (openError != 0) {
            return std::exchange(openError, 0);
        }
        if (write && readOnly) {
            return EROFS;
        }
        if (!write && files_.count(key) == 0) {
            return ENOENT;
        }
        files_[key];
        object = std::make_shared<MockDfsObject>(key, releases);
        opens.fetch_add(1, std::memory_order_relaxed);
        (write ? writeOpens : readOpens).fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    int openError = 0;
    bool readOnly = false;
    std::atomic<size_t> opens{0};
    std::atomic<size_t> writeOpens{0};
    std::atomic<size_t> readOpens{0};
    std::shared_ptr<std::atomic<size_t>> releases = std::make_shared<std::atomic<size_t>>(0);

    int
    submitRead(const std::shared_ptr<iDfsObject> &object,
               uintptr_t data_ptr,
               size_t data_len,
               uint64_t offset,
               completion_t completion) override {
        if (shouldBackpressure()) {
            return EAGAIN;
        }
        const auto path = std::static_pointer_cast<MockDfsObject>(object)->path;
        schedule([this, path, data_ptr, data_len, offset, completion = std::move(completion)] {
            size_t bytes_read = 0;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                auto it = files_.find(path);
                if (it != files_.end() && offset < it->second.size()) {
                    bytes_read =
                        std::min(data_len, it->second.size() - static_cast<size_t>(offset));
                    std::memcpy(
                        reinterpret_cast<void *>(data_ptr), it->second.data() + offset, bytes_read);
                }
            }
            completion(0, bytes_read);
        });
        return 0;
    }

    int
    submitWrite(const std::shared_ptr<iDfsObject> &object,
                uintptr_t data_ptr,
                size_t data_len,
                uint64_t offset,
                completion_t completion) override {
        if (shouldBackpressure()) {
            return EAGAIN;
        }
        const auto path = std::static_pointer_cast<MockDfsObject>(object)->path;
        schedule([this, path, data_ptr, data_len, offset, completion = std::move(completion)] {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                auto &file = files_[path];
                if (file.size() < offset + data_len) {
                    file.resize(offset + data_len);
                }
                std::memcpy(file.data() + offset, reinterpret_cast<void *>(data_ptr), data_len);
            }
            completion(0, data_len);
        });
        return 0;
    }

    int
    exists(std::string_view path, bool &result) override {
        std::lock_guard<std::mutex> lock(mutex_);
        result = files_.count(std::string(path)) != 0;
        return 0;
    }

    int
    progress() override {
        progressCount_.fetch_add(1, std::memory_order_relaxed);
        return progressError_;
    }

    void
    failProgress(int error) {
        progressError_ = error;
    }

    void
    put(std::string path, std::vector<char> value) {
        std::lock_guard<std::mutex> lock(mutex_);
        files_[std::move(path)] = std::move(value);
    }

    void
    deferCompletions(bool value) {
        defer_ = value;
    }

    void
    backpressureOnSubmission(size_t submission) {
        submissionCount_.store(0, std::memory_order_relaxed);
        eagainSubmission_.store(submission, std::memory_order_relaxed);
    }

    size_t
    submissionCount() const {
        return submissionCount_.load(std::memory_order_relaxed);
    }

    size_t
    progressCount() const {
        return progressCount_.load(std::memory_order_relaxed);
    }

    void
    completeAll() {
        std::deque<std::function<void()>> pending;
        {
            std::lock_guard<std::mutex> lock(pendingMutex_);
            pending.swap(pending_);
        }
        for (auto &completion : pending) {
            completion();
        }
    }

private:
    int progressError_ = 0;

    bool
    shouldBackpressure() {
        const size_t submission = submissionCount_.fetch_add(1, std::memory_order_relaxed) + 1;
        return submission == eagainSubmission_.load(std::memory_order_relaxed);
    }

    void
    schedule(std::function<void()> operation) {
        if (!defer_) {
            operation();
            return;
        }
        std::lock_guard<std::mutex> lock(pendingMutex_);
        pending_.push_back(std::move(operation));
    }

    std::mutex mutex_;
    std::map<std::string, std::vector<char>> files_;
    bool defer_ = false;
    std::atomic<size_t> submissionCount_{0};
    std::atomic<size_t> eagainSubmission_{0};
    std::atomic<size_t> progressCount_{0};
    std::mutex pendingMutex_;
    std::deque<std::function<void()>> pending_;
};

nixl_status_t
waitFor(nixlDaosEngine &engine, nixlBackendReqH *handle) {
    for (int attempt = 0; attempt < 1000; ++attempt) {
        const nixl_status_t status = engine.checkXfer(handle);
        if (status != NIXL_IN_PROG) {
            return status;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return NIXL_IN_PROG;
}

class DaosEngineTest : public testing::Test {
protected:
    void
    SetUp() override {
        init_.localAgent = "daos-test-agent";
        init_.type = "DAOS";
        init_.customParams = &params_;
        init_.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_NONE;
        client_ = std::make_shared<MockDfsClient>();
        engine_ = std::make_unique<nixlDaosEngine>(&init_, client_);
    }

    nixl_b_params_t params_;
    nixlBackendInitParams init_;
    std::shared_ptr<MockDfsClient> client_;
    std::unique_ptr<nixlDaosEngine> engine_;
};

TEST_F(DaosEngineTest, ReportsObjectStorageCapabilities) {
    EXPECT_TRUE(engine_->supportsLocal());
    EXPECT_FALSE(engine_->supportsRemote());
    EXPECT_FALSE(engine_->supportsCapability(nixl_backend_capability_t::NOTIF));
    EXPECT_EQ(engine_->getSupportedMems(), (nixl_mem_list_t{DRAM_SEG, OBJ_SEG}));
}

TEST_F(DaosEngineTest, ReportsEventQueueTuningParameters) {
    const auto params = nixlDaosEngine::getPluginParams();
    EXPECT_EQ(params.at("object_class"), "");
    EXPECT_EQ(params.at("object_class_hint"), "");
    EXPECT_EQ(params.at("oclass_id"), "0");
    EXPECT_EQ(params.at("num_event_queues"), "1");
    EXPECT_EQ(params.at("max_inflight_per_queue"), "1024");
    EXPECT_EQ(params.at("submission_batch_size"), "32");
    EXPECT_EQ(params.at("completion_batch_size"), "128");
    EXPECT_EQ(params.at("progress_cpu_affinity"), "");
}

TEST_F(DaosEngineTest, CheckXferDrivesClientProgress) {
    nixlBlobDesc registration(0, 4, 1, "manual-progress");
    nixlBackendMD *metadata = nullptr;
    ASSERT_EQ(engine_->registerMem(registration, OBJ_SEG, metadata), NIXL_SUCCESS);

    std::array<char, 4> source{'d', 'a', 'o', 's'};
    nixl_meta_dlist_t local(DRAM_SEG);
    nixl_meta_dlist_t remote(OBJ_SEG);
    local.addDesc(
        nixlMetaDesc(reinterpret_cast<uintptr_t>(source.data()), source.size(), 0, nullptr));
    remote.addDesc(nixlMetaDesc(0, source.size(), 1, metadata));

    nixlBackendReqH *handle = nullptr;
    ASSERT_EQ(engine_->prepXfer(NIXL_WRITE, local, remote, init_.localAgent, handle), NIXL_SUCCESS);
    ASSERT_EQ(engine_->postXfer(NIXL_WRITE, local, remote, init_.localAgent, handle), NIXL_IN_PROG);
    EXPECT_EQ(client_->progressCount(), 0);
    EXPECT_EQ(engine_->checkXfer(handle), NIXL_SUCCESS);
    EXPECT_EQ(client_->progressCount(), 1);

    EXPECT_EQ(engine_->releaseReqH(handle), NIXL_SUCCESS);
    EXPECT_EQ(engine_->deregisterMem(metadata), NIXL_SUCCESS);
}

TEST_F(DaosEngineTest, WritesAndReadsAtOffset) {
    nixlBlobDesc registration(0, 16, 7, "layers/0/cache.bin");
    nixlBackendMD *metadata = nullptr;
    ASSERT_EQ(engine_->registerMem(registration, OBJ_SEG, metadata), NIXL_SUCCESS);
    ASSERT_NE(metadata, nullptr);

    std::vector<char> source{'n', 'i', 'x', 'l'};
    nixl_meta_dlist_t local_write(DRAM_SEG);
    nixl_meta_dlist_t remote_write(OBJ_SEG);
    local_write.addDesc(
        nixlMetaDesc(reinterpret_cast<uintptr_t>(source.data()), source.size(), 0, nullptr));
    remote_write.addDesc(nixlMetaDesc(3, source.size(), 7, metadata));

    nixlBackendReqH *write_handle = nullptr;
    ASSERT_EQ(
        engine_->prepXfer(NIXL_WRITE, local_write, remote_write, init_.localAgent, write_handle),
        NIXL_SUCCESS);
    ASSERT_EQ(
        engine_->postXfer(NIXL_WRITE, local_write, remote_write, init_.localAgent, write_handle),
        NIXL_IN_PROG);
    EXPECT_EQ(waitFor(*engine_, write_handle), NIXL_SUCCESS);
    EXPECT_EQ(engine_->releaseReqH(write_handle), NIXL_SUCCESS);

    std::vector<char> destination(source.size());
    nixl_meta_dlist_t local_read(DRAM_SEG);
    nixl_meta_dlist_t remote_read(OBJ_SEG);
    local_read.addDesc(nixlMetaDesc(
        reinterpret_cast<uintptr_t>(destination.data()), destination.size(), 0, nullptr));
    remote_read.addDesc(nixlMetaDesc(3, destination.size(), 7, metadata));

    nixlBackendReqH *read_handle = nullptr;
    ASSERT_EQ(engine_->prepXfer(NIXL_READ, local_read, remote_read, init_.localAgent, read_handle),
              NIXL_SUCCESS);
    ASSERT_EQ(engine_->postXfer(NIXL_READ, local_read, remote_read, init_.localAgent, read_handle),
              NIXL_IN_PROG);
    EXPECT_EQ(waitFor(*engine_, read_handle), NIXL_SUCCESS);
    EXPECT_EQ(destination, source);
    EXPECT_EQ(engine_->releaseReqH(read_handle), NIXL_SUCCESS);
    EXPECT_EQ(engine_->deregisterMem(metadata), NIXL_SUCCESS);
}

nixl_status_t
transferOnce(nixlDaosEngine &engine,
             const std::string &agent,
             nixl_xfer_op_t operation,
             std::vector<char> &buffer,
             uint64_t dev_id,
             nixlBackendMD *metadata) {
    nixl_meta_dlist_t local(DRAM_SEG);
    nixl_meta_dlist_t remote(OBJ_SEG);
    local.addDesc(
        nixlMetaDesc(reinterpret_cast<uintptr_t>(buffer.data()), buffer.size(), 0, nullptr));
    remote.addDesc(nixlMetaDesc(0, buffer.size(), dev_id, metadata));

    nixlBackendReqH *handle = nullptr;
    nixl_status_t status = engine.prepXfer(operation, local, remote, agent, handle);
    if (status != NIXL_SUCCESS) {
        return status;
    }
    status = engine.postXfer(operation, local, remote, agent, handle);
    if (status == NIXL_IN_PROG) {
        status = waitFor(engine, handle);
    }
    engine.releaseReqH(handle);
    return status;
}

TEST_F(DaosEngineTest, OpensAtRegistrationAndReusesHandle) {
    nixlBlobDesc registration(0, 16, 7, "kv/0");
    nixlBackendMD *metadata = nullptr;
    ASSERT_EQ(engine_->registerMem(registration, OBJ_SEG, metadata), NIXL_SUCCESS);
    EXPECT_EQ(client_->writeOpens.load(), 1u);

    // A new request per transfer, as LMCache makes them
    std::vector<char> buffer(4, 'k');
    for (const nixl_xfer_op_t operation : {NIXL_WRITE, NIXL_WRITE, NIXL_READ}) {
        EXPECT_EQ(transferOnce(*engine_, init_.localAgent, operation, buffer, 7, metadata),
                  NIXL_SUCCESS);
    }
    EXPECT_EQ(client_->opens.load(), 1u);
    EXPECT_EQ(client_->releases->load(), 0u);

    EXPECT_EQ(engine_->deregisterMem(metadata), NIXL_SUCCESS);
    EXPECT_EQ(client_->releases->load(), 1u);
}

TEST_F(DaosEngineTest, ReadOnlyBackendOpensReadOnlyAtRegistration) {
    client_->put("kv/1", {'r', 'r', 'r', 'r'});
    client_->readOnly = true;

    nixlBlobDesc registration(0, 16, 8, "kv/1");
    nixlBackendMD *metadata = nullptr;
    ASSERT_EQ(engine_->registerMem(registration, OBJ_SEG, metadata), NIXL_SUCCESS);
    EXPECT_EQ(client_->readOpens.load(), 1u);

    std::vector<char> buffer(4);
    EXPECT_EQ(transferOnce(*engine_, init_.localAgent, NIXL_READ, buffer, 8, metadata),
              NIXL_SUCCESS);
    EXPECT_EQ(buffer, std::vector<char>(4, 'r'));
    EXPECT_EQ(client_->opens.load(), 1u);
    EXPECT_EQ(engine_->deregisterMem(metadata), NIXL_SUCCESS);
}

TEST_F(DaosEngineTest, OpensAtTransferWhenRegistrationOpenFails) {
    client_->openError = EIO;
    nixlBlobDesc registration(0, 16, 9, "kv/2");
    nixlBackendMD *metadata = nullptr;
    ASSERT_EQ(engine_->registerMem(registration, OBJ_SEG, metadata), NIXL_SUCCESS);
    EXPECT_EQ(client_->opens.load(), 0u);

    std::vector<char> buffer(4, 'w');
    client_->openError = EIO;
    EXPECT_EQ(transferOnce(*engine_, init_.localAgent, NIXL_WRITE, buffer, 9, metadata),
              NIXL_ERR_BACKEND);

    for (const nixl_xfer_op_t operation : {NIXL_WRITE, NIXL_READ, NIXL_WRITE}) {
        EXPECT_EQ(transferOnce(*engine_, init_.localAgent, operation, buffer, 9, metadata),
                  NIXL_SUCCESS);
    }
    EXPECT_EQ(client_->opens.load(), 1u);
    EXPECT_EQ(engine_->deregisterMem(metadata), NIXL_SUCCESS);
}

TEST_F(DaosEngineTest, QueryReportsExistingAndMissingPaths) {
    client_->put("present", {'x'});

    nixl_reg_dlist_t descriptors(OBJ_SEG);
    descriptors.addDesc(nixlBlobDesc(0, 1, 1, "present"));
    descriptors.addDesc(nixlBlobDesc(0, 1, 2, "missing"));
    std::vector<nixl_query_resp_t> response;
    EXPECT_EQ(engine_->queryMem(descriptors, response), NIXL_SUCCESS);
    ASSERT_EQ(response.size(), 2);
    EXPECT_TRUE(response[0].has_value());
    EXPECT_FALSE(response[1].has_value());
}

TEST_F(DaosEngineTest, RepostsCompletedRequestHandle) {
    nixlBlobDesc registration(0, 4, 1, "reposted");
    nixlBackendMD *metadata = nullptr;
    ASSERT_EQ(engine_->registerMem(registration, OBJ_SEG, metadata), NIXL_SUCCESS);

    std::vector<char> source{'d', 'a', 'o', 's'};
    nixl_meta_dlist_t local(DRAM_SEG);
    nixl_meta_dlist_t remote(OBJ_SEG);
    local.addDesc(
        nixlMetaDesc(reinterpret_cast<uintptr_t>(source.data()), source.size(), 0, nullptr));
    remote.addDesc(nixlMetaDesc(0, source.size(), 1, metadata));

    nixlBackendReqH *handle = nullptr;
    ASSERT_EQ(engine_->prepXfer(NIXL_WRITE, local, remote, init_.localAgent, handle), NIXL_SUCCESS);
    ASSERT_EQ(engine_->postXfer(NIXL_WRITE, local, remote, init_.localAgent, handle), NIXL_IN_PROG);
    ASSERT_EQ(waitFor(*engine_, handle), NIXL_SUCCESS);

    const std::array<char, 4> replacement{'n', 'i', 'x', 'l'};
    std::copy(replacement.begin(), replacement.end(), source.begin());
    ASSERT_EQ(engine_->postXfer(NIXL_WRITE, local, remote, init_.localAgent, handle), NIXL_IN_PROG);
    EXPECT_EQ(waitFor(*engine_, handle), NIXL_SUCCESS);
    EXPECT_EQ(engine_->releaseReqH(handle), NIXL_SUCCESS);

    std::vector<char> destination(source.size());
    nixl_meta_dlist_t local_read(DRAM_SEG);
    nixl_meta_dlist_t remote_read(OBJ_SEG);
    local_read.addDesc(nixlMetaDesc(
        reinterpret_cast<uintptr_t>(destination.data()), destination.size(), 0, nullptr));
    remote_read.addDesc(nixlMetaDesc(0, destination.size(), 1, metadata));

    nixlBackendReqH *read_handle = nullptr;
    ASSERT_EQ(engine_->prepXfer(NIXL_READ, local_read, remote_read, init_.localAgent, read_handle),
              NIXL_SUCCESS);
    ASSERT_EQ(engine_->postXfer(NIXL_READ, local_read, remote_read, init_.localAgent, read_handle),
              NIXL_IN_PROG);
    EXPECT_EQ(waitFor(*engine_, read_handle), NIXL_SUCCESS);
    EXPECT_EQ(destination, source);
    EXPECT_EQ(engine_->releaseReqH(read_handle), NIXL_SUCCESS);
    EXPECT_EQ(engine_->deregisterMem(metadata), NIXL_SUCCESS);
}

TEST_F(DaosEngineTest, RetriesSubmissionBackpressure) {
    nixlBlobDesc registration(0, 8, 1, "backpressure");
    nixlBackendMD *metadata = nullptr;
    ASSERT_EQ(engine_->registerMem(registration, OBJ_SEG, metadata), NIXL_SUCCESS);

    std::array<char, 8> source{'d', 'a', 'o', 's', 'n', 'i', 'x', 'l'};
    nixl_meta_dlist_t local(DRAM_SEG);
    nixl_meta_dlist_t remote(OBJ_SEG);
    local.addDesc(nixlMetaDesc(reinterpret_cast<uintptr_t>(source.data()), 4, 0, nullptr));
    local.addDesc(nixlMetaDesc(reinterpret_cast<uintptr_t>(source.data() + 4), 4, 0, nullptr));
    remote.addDesc(nixlMetaDesc(0, 4, 1, metadata));
    remote.addDesc(nixlMetaDesc(4, 4, 1, metadata));

    nixlBackendReqH *handle = nullptr;
    ASSERT_EQ(engine_->prepXfer(NIXL_WRITE, local, remote, init_.localAgent, handle), NIXL_SUCCESS);
    client_->backpressureOnSubmission(2);
    ASSERT_EQ(engine_->postXfer(NIXL_WRITE, local, remote, init_.localAgent, handle), NIXL_IN_PROG);
    EXPECT_EQ(waitFor(*engine_, handle), NIXL_SUCCESS);
    EXPECT_EQ(client_->submissionCount(), 3);

    EXPECT_EQ(engine_->releaseReqH(handle), NIXL_SUCCESS);
    EXPECT_EQ(engine_->deregisterMem(metadata), NIXL_SUCCESS);
}

TEST_F(DaosEngineTest, ReleaseRetriesSubmissionBackpressure) {
    nixlBlobDesc registration(0, 4, 1, "release-backpressure");
    nixlBackendMD *metadata = nullptr;
    ASSERT_EQ(engine_->registerMem(registration, OBJ_SEG, metadata), NIXL_SUCCESS);

    std::array<char, 4> source{'d', 'a', 'o', 's'};
    nixl_meta_dlist_t local(DRAM_SEG);
    nixl_meta_dlist_t remote(OBJ_SEG);
    local.addDesc(
        nixlMetaDesc(reinterpret_cast<uintptr_t>(source.data()), source.size(), 0, nullptr));
    remote.addDesc(nixlMetaDesc(0, source.size(), 1, metadata));

    nixlBackendReqH *handle = nullptr;
    ASSERT_EQ(engine_->prepXfer(NIXL_WRITE, local, remote, init_.localAgent, handle), NIXL_SUCCESS);
    client_->backpressureOnSubmission(1);
    ASSERT_EQ(engine_->postXfer(NIXL_WRITE, local, remote, init_.localAgent, handle), NIXL_IN_PROG);
    EXPECT_EQ(engine_->releaseReqH(handle), NIXL_SUCCESS);
    EXPECT_EQ(client_->submissionCount(), 2);

    EXPECT_EQ(engine_->deregisterMem(metadata), NIXL_SUCCESS);
}

TEST_F(DaosEngineTest, RefusesToReleaseARequestBeforeEventCompletion) {
    client_->deferCompletions(true);
    nixlBlobDesc registration(0, 4, 1, "deferred");
    nixlBackendMD *metadata = nullptr;
    ASSERT_EQ(engine_->registerMem(registration, OBJ_SEG, metadata), NIXL_SUCCESS);

    std::vector<char> source{'d', 'a', 'o', 's'};
    nixl_meta_dlist_t local(DRAM_SEG);
    nixl_meta_dlist_t remote(OBJ_SEG);
    local.addDesc(
        nixlMetaDesc(reinterpret_cast<uintptr_t>(source.data()), source.size(), 0, nullptr));
    remote.addDesc(nixlMetaDesc(0, source.size(), 1, metadata));

    nixlBackendReqH *handle = nullptr;
    ASSERT_EQ(engine_->prepXfer(NIXL_WRITE, local, remote, init_.localAgent, handle), NIXL_SUCCESS);
    ASSERT_EQ(engine_->postXfer(NIXL_WRITE, local, remote, init_.localAgent, handle), NIXL_IN_PROG);
    EXPECT_EQ(engine_->checkXfer(handle), NIXL_IN_PROG);
    EXPECT_EQ(engine_->releaseReqH(handle), NIXL_ERR_NOT_ALLOWED);

    // An EQ-wide error must not report terminal status or release a request
    // whose accepted operations still own the caller's buffers.
    client_->failProgress(-EIO);
    EXPECT_EQ(engine_->checkXfer(handle), NIXL_IN_PROG);
    EXPECT_EQ(engine_->releaseReqH(handle), NIXL_ERR_NOT_ALLOWED);

    client_->completeAll();
    EXPECT_EQ(engine_->checkXfer(handle), NIXL_SUCCESS);
    EXPECT_EQ(engine_->releaseReqH(handle), NIXL_SUCCESS);
    EXPECT_EQ(engine_->deregisterMem(metadata), NIXL_SUCCESS);
}

class DaosBufferTest : public DaosEngineTest {
protected:
    void
    SetUp() override {
        DaosEngineTest::SetUp();
        const auto address = reinterpret_cast<uintptr_t>(source_.data());
        nixlBlobDesc buffer(address, source_.size(), 0, "");
        nixlBlobDesc object(0, source_.size(), 1, "buffer");
        ASSERT_EQ(engine_->registerMem(buffer, DRAM_SEG, bufferMD_), NIXL_SUCCESS);
        ASSERT_EQ(engine_->registerMem(object, OBJ_SEG, objectMD_), NIXL_SUCCESS);
        local_.addDesc(nixlMetaDesc(address, source_.size(), 0, bufferMD_));
        remote_.addDesc(nixlMetaDesc(0, source_.size(), 1, objectMD_));
        ASSERT_EQ(engine_->prepXfer(NIXL_WRITE, local_, remote_, init_.localAgent, handle_),
                  NIXL_SUCCESS);
    }

    void
    TearDown() override {
        EXPECT_EQ(engine_->releaseReqH(handle_), NIXL_SUCCESS);
        EXPECT_EQ(engine_->deregisterMem(objectMD_), NIXL_SUCCESS);
    }

    nixl_status_t
    post() {
        return engine_->postXfer(NIXL_WRITE, local_, remote_, init_.localAgent, handle_);
    }

    std::array<char, 4> source_{'d', 'a', 'o', 's'};
    nixl_meta_dlist_t local_{DRAM_SEG};
    nixl_meta_dlist_t remote_{OBJ_SEG};
    nixlBackendMD *bufferMD_ = nullptr;
    nixlBackendMD *objectMD_ = nullptr;
    nixlBackendReqH *handle_ = nullptr;
};

TEST_F(DaosBufferTest, DeregisterWaitsForOperationsOnTheBuffer) {
    client_->deferCompletions(true);
    ASSERT_EQ(post(), NIXL_IN_PROG);

    std::atomic<bool> deregistered{false};
    std::thread deregister([&] {
        EXPECT_EQ(engine_->deregisterMem(bufferMD_), NIXL_SUCCESS);
        deregistered = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_FALSE(deregistered);

    client_->completeAll();
    deregister.join();
    EXPECT_EQ(engine_->checkXfer(handle_), NIXL_SUCCESS);
}

TEST_F(DaosBufferTest, DeregisterDoesNotWaitForUnsubmittedOperations) {
    client_->backpressureOnSubmission(1);
    ASSERT_EQ(post(), NIXL_IN_PROG);

    EXPECT_EQ(engine_->deregisterMem(bufferMD_), NIXL_SUCCESS);
    EXPECT_EQ(engine_->checkXfer(handle_), NIXL_ERR_BACKEND);
    EXPECT_EQ(client_->submissionCount(), 1);
}

TEST_F(DaosBufferTest, RepostAfterDeregisterFails) {
    ASSERT_EQ(post(), NIXL_IN_PROG);
    EXPECT_EQ(engine_->checkXfer(handle_), NIXL_SUCCESS);

    EXPECT_EQ(engine_->deregisterMem(bufferMD_), NIXL_SUCCESS);
    client_->backpressureOnSubmission(0);
    ASSERT_EQ(post(), NIXL_IN_PROG);
    EXPECT_EQ(engine_->checkXfer(handle_), NIXL_ERR_BACKEND);
    EXPECT_EQ(client_->submissionCount(), 0);
}

} // namespace
