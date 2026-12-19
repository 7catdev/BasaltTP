// src/models/mistral5/tp_experts.cpp - Mistral 5 TP=2 dual-GPU routed-expert store (implementation placeholder).
#include "models/mistral5/tp_experts.hpp"

#include "models/mistral5/tp_worker.hpp"

namespace basalt::models::mistral5 {

struct TpExpertStore::Impl {};

TpExpertStore::TpExpertStore() : impl_(std::make_unique<Impl>()) {}
TpExpertStore::~TpExpertStore() = default;

bool TpExpertStore::open(const Config&, TpWorker&, core::LoadPlan&, std::string& err) {
    err = "TpExpertStore::open not implemented";
    return false;
}
bool TpExpertStore::attach(TpWorker&, std::string& err) {
    err = "TpExpertStore::attach not implemented";
    return false;
}
const unsigned long long* TpExpertStore::tab(int, int) const { return nullptr; }
const unsigned long long* TpExpertStore::ring_tab_r0(int) const { return nullptr; }
const uint8_t* TpExpertStore::own_mask(int, int) const { return nullptr; }
const uint8_t* TpExpertStore::resident_dev(int, int, int) const { return nullptr; }
const uint8_t* TpExpertStore::host_blob(int, int) const { return nullptr; }
bool TpExpertStore::host_pinned(int, int) const { return false; }
bool TpExpertStore::begin_window(cudaStream_t, cudaStream_t, TpWorker&, std::string& err) {
    err = "TpExpertStore::begin_window not implemented";
    return false;
}
void TpExpertStore::ring_r0(int, int, const float*, const int32_t*, cudaStream_t) {}
void TpExpertStore::merge_r0(int, int, const int32_t*, float*, cudaStream_t, const void*, size_t) {}
void TpExpertStore::mark_done_r1(int, cudaStream_t) {}
void TpExpertStore::issue_copies(TpWorker&) {}
void TpExpertStore::end_window_r0(int, cudaStream_t) {}
void TpExpertStore::settle_rows(int, int) {}
bool TpExpertStore::prompt_begin(cudaStream_t, cudaStream_t, TpWorker&, std::string& err) {
    err = "TpExpertStore::prompt_begin not implemented";
    return false;
}
bool TpExpertStore::lend(uint64_t, uint64_t, TpWorker&) { return false; }
void TpExpertStore::lend_all(TpWorker&) {}
bool TpExpertStore::reclaim(TpWorker&, std::string& err, bool) {
    err = "TpExpertStore::reclaim not implemented";
    return false;
}
void TpExpertStore::shrink(TpWorker&) {}
void TpExpertStore::grow(TpWorker&) {}
bool TpExpertStore::off_card() const { return false; }
bool TpExpertStore::frozen() const { return false; }
uint64_t TpExpertStore::free_floor() const { return 0; }
bool TpExpertStore::failed(std::string&) const { return false; }
int64_t TpExpertStore::gpu_slots(int) const { return 0; }
uint64_t TpExpertStore::gpu_bytes(int) const { return 0; }
uint64_t TpExpertStore::ram_bytes() const { return 0; }
int64_t TpExpertStore::hits() const { return 0; }
int64_t TpExpertStore::lookups() const { return 0; }
int64_t TpExpertStore::offloaded() const { return 0; }
std::string TpExpertStore::info_words(const char*) const { return {}; }
std::vector<model::ModelSession::CardExperts> TpExpertStore::experts_by_card() const { return {}; }

}  // namespace basalt::models::mistral5
