// CPU MoE AVX-VNNI + 64B Q3 Repack, Multi-Arch Route Profiles, and Peer-GPU L1.5 Bank Host Tests (PR #332)
#include "../src/peer_gpu_pool.hpp"

static void test_device_route_profiles() {
    using namespace ink;
    auto ada = resolve_cuda_route_profile(8, 9, 6.0);
    EXPECT_EQ(ada.route_name, std::string("ada-smallbox-hybrid"));
    EXPECT_TRUE(ada.supports_fp8_tc && !ada.supports_nvfp4_tc);
    EXPECT_EQ(ada.preferred_kv_format, std::string("int4_bms"));

    auto hopper = resolve_cuda_route_profile(9, 0, 80.0);
    EXPECT_EQ(hopper.route_name, std::string("hopper-fp8-wgmma"));
    EXPECT_TRUE(hopper.supports_fp8_tc);
    EXPECT_EQ(hopper.recommended_chunk, 4096);

    auto bw = resolve_cuda_route_profile(12, 1, 121.0);
    EXPECT_EQ(bw.route_name, std::string("blackwell-gb10-unified"));
    EXPECT_TRUE(bw.supports_nvfp4_tc);

    auto rocm = resolve_rocm_route_profile("gfx950");
    EXPECT_EQ(rocm.route_name, std::string("cdna4-fp8-mfma"));
    EXPECT_TRUE(rocm.supports_nvfp4_tc);

    auto metal = resolve_metal_route_profile(4, 16.0);
    EXPECT_EQ(metal.route_name, std::string("metal4-smallbox"));
    EXPECT_EQ(metal.preferred_kv_format, std::string("int4_bms"));
}

static void test_q3_repack_cache_and_parity() {
    using namespace ink;
    EXPECT_TRUE(cpu_detail::cpu_moe_active_isa_name() != nullptr);
#if defined(__AVX2__)
    const int D = 128, inter = 64, gD = D / 64, gI = inter / 64;
    std::vector<uint8_t> w13_lo(static_cast<size_t>(2 * inter) * (D / 4), 0x55);
    std::vector<uint8_t> w13_hi(static_cast<size_t>(2 * inter) * (D / 8), 0xAA);
    std::vector<uint16_t> w13_sc(static_cast<size_t>(2 * inter) * gD, 0x3800);
    std::vector<uint16_t> w13_mn(static_cast<size_t>(2 * inter) * gD, 0xB400);
    std::vector<uint8_t> w2_lo(static_cast<size_t>(D) * (inter / 4), 0x33);
    std::vector<uint8_t> w2_hi(static_cast<size_t>(D) * (inter / 8), 0xCC);
    std::vector<uint16_t> w2_sc(static_cast<size_t>(D) * gI, 0x3800);
    std::vector<uint16_t> w2_mn(static_cast<size_t>(D) * gI, 0xB400);

    ExpertWeightView vw{};
    vw.kind = MoeQuantKind::Q3_G64;
    vw.w13_a = w13_lo.data(); vw.w13_b = w13_hi.data();
    vw.w13_sc_f16 = w13_sc.data(); vw.w13_mn_f16 = w13_mn.data();
    vw.w2_a = w2_lo.data(); vw.w2_b = w2_hi.data();
    vw.w2_sc_f16 = w2_sc.data(); vw.w2_mn_f16 = w2_mn.data();

    Q3RepackCache cache;
    cache.init(1);
    ExpertWeightView vw0 = vw;
    auto pin0 = cache.attach(0, 0, D, inter, vw0);
    EXPECT_TRUE(pin0 && vw0.w13_repacked && vw0.w2_repacked && cache.builds() == 1);
    ExpertWeightView vw1 = vw;
    auto pin1 = cache.attach(0, 1, D, inter, vw1);
    EXPECT_TRUE(pin1 && cache.evictions() == 1 && cache.size() == 1);

    std::vector<uint16_t> x(static_cast<size_t>(D));
    for (int i = 0; i < D; ++i) x[i] = cpu_detail::f32_to_bf16(0.1f * ((i % 7) - 3));
    int32_t tids[1] = {0};
    float gams[1] = {0.75f};
    std::vector<float> out_u(static_cast<size_t>(D), 0.0f), out_r(static_cast<size_t>(D), 0.0f);
    CpuMoeExecutor exec(2);
    exec.run_single_expert(vw, x.data(), tids, gams, out_u.data(), 1, D, inter, 4.0f, 25.0f);
    exec.run_single_expert(vw0, x.data(), tids, gams, out_r.data(), 1, D, inter, 4.0f, 25.0f);
    for (int i = 0; i < D; ++i) EXPECT_TRUE(std::fabs(out_u[i] - out_r[i]) < 1e-4f);
#endif
}

static void test_peer_gpu_expert_bank() {
    using namespace ink;
    PeerGpuDeviceInfo peer;
    peer.device_id = 1; peer.name = "RTX 3090"; peer.cc_major = 8; peer.cc_minor = 6;
    peer.total_vram_bytes = 24ULL << 30; peer.usable_vram_bytes = 4096;
    peer.can_p2p_from_primary = true; peer.est_transfer_gbps = 25.0;
    auto dec = choose_peer_expert_route(12 * 1024 * 1024, 8, false, &peer, 14.0, 2.5);
    EXPECT_TRUE(dec.route == PeerExpertRoute::PeerVramP2P && dec.peer_device_id == 1);

    PeerGpuExpertBank bank;
    EXPECT_TRUE(bank.init(0, 1024, {peer}, false) && bank.total_slots() == 4);
    std::vector<uint8_t> a(1024, 0xA5), b(1024, 0x5A), c(1024, 0x3C), d(1024, 0xC3), e(1024, 0x77), out(1024, 0);
    EXPECT_TRUE(bank.put_from_host(0, 1, a.data(), 1024) && bank.put_from_host(0, 2, b.data(), 1024));
    EXPECT_TRUE(bank.put_from_host(0, 3, c.data(), 1024) && bank.put_from_host(0, 4, d.data(), 1024));
    for (int i = 0; i < 4; ++i) EXPECT_TRUE(bank.fetch_expert(0, 1, out.data(), 1024));
    EXPECT_TRUE(out == a);
    EXPECT_TRUE(bank.fetch_expert(0, 3, out.data(), 1024) && bank.fetch_expert(0, 4, out.data(), 1024));
    EXPECT_TRUE(bank.put_from_host(0, 5, e.data(), 1024) && bank.stats().evictions == 1);
    EXPECT_TRUE(bank.find_peer_for_expert(0, 1) != nullptr && bank.find_peer_for_expert(0, 2) == nullptr);
}
