#include "runtime/mlu_runtime_common.h"

#include <cstdlib>
#include <string>

#include "glog/logging.h"

#include "common/common_mlu.h"

namespace infini_train::core::mlu {

MluEvent::MluEvent(EventFlag /*flags*/) {
    // CNRT notifier creation has no flags; wait/query implement the event semantics.
    MLU_CNRT_CHECK(cnrtNotifierCreate(&notifier_));
}

MluEvent::~MluEvent() {
    if (notifier_ != nullptr) {
        MLU_CNRT_CHECK(cnrtNotifierDestroy(notifier_));
    }
}

cnrtNotifier_t MluEvent::mlu_notifier() const { return notifier_; }

MluStream::MluStream() { MLU_CNRT_CHECK(cnrtQueueCreate(&queue_)); }

MluStream::MluStream(int priority) { MLU_CNRT_CHECK(cnrtQueueCreateWithPriority(&queue_, 0, priority)); }

MluStream::~MluStream() {
    // Do nothing.
}

cnrtQueue_t MluStream::mlu_queue() const { return queue_; }

#ifdef USE_CNNL
MluBlasHandle::MluBlasHandle(Stream *stream) {
    MLU_CNNL_CHECK(cnnlCreate(&cnnl_handle_));
    // Bind the handle to the current queue to preserve stream ordering.
    MLU_CNNL_CHECK(cnnlSetQueue(cnnl_handle_, dynamic_cast<MluStream *>(stream)->mlu_queue()));
}

MluBlasHandle::~MluBlasHandle() {
    // Do nothing.
}

cnnlHandle_t MluBlasHandle::cnnl_handle() const { return cnnl_handle_; }
#endif // USE_CNNL

namespace {

bool DebugFlagEnabled(const char *env_name) {
    const char *raw = std::getenv(env_name);
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    const std::string v(raw);
    if (v == "0" || v == "false" || v == "FALSE" || v == "off") {
        return false;
    }
    if (v == "1" || v == "true" || v == "TRUE" || v == "on") {
        return true;
    }
    LOG(WARNING) << "env " << env_name << "=" << v << " is not a recognised flag value; treated as disabled";
    return false;
}

bool CheckSyncResult(cnrtRet_t ret, const char *kernel_name) {
    if (ret == cnrtSuccess) {
        return true;
    }
    // Debugging mode: after an SDK failure the queue is no longer trustworthy; stop here so
    // that the first failure is not masked by later errors.
    int dev_id = -1;
    cnrtGetDevice(&dev_id);
    LOG(FATAL) << "MLU debug: kernel '" << kernel_name << "' failed (cnrtQueueSync ret=" << static_cast<int>(ret)
               << ", device=" << dev_id << ")";
    return false;
}

} // namespace

void DebugSyncQueue(cnrtQueue_t queue, const char *kernel_name) {
    if (!DebugFlagEnabled("MLU_DEBUG_SYNC")) {
        return;
    }
    CheckSyncResult(cnrtQueueSync(queue), kernel_name);
    LOG(INFO) << "MLU kernel synced: " << kernel_name;
}

} // namespace infini_train::core::mlu
