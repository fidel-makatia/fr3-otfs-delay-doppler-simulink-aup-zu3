`timescale 1ns / 1ps
// =============================================================================
// Module : otfs_axis_dma_top
// Project: Extreme-Mobility (250 km/h) 6G FR3 (10.50 GHz) 10-Byte Deep-Unfolded
//          248-DSP Zak-OTFS Delay-Doppler Receiver (`OTFS_ZAK_240DSP_DUT`)
// Target : Real Digital AUP-ZU3 (AMD Zynq UltraScale+ XCZU3EG-2SFVC784E)
//
// In-Band 1,036-Beat OTFS Frame Format on `s_axis` (128 bits = 8 x int16 Q2.13/beat):
//   - Beats 0..5    : `w_rake[d=0..2, n=0..7]` (2 beats/tap, 4 complex/beat)
//   - Beat  6       : `g_cyc[0..2]` = `[g_m1, g_0, g_p1]` in complex lanes 0..2
//   - Beat  7       : Reserved header padding
//   - Beats 8..1035 : `514` Zak delay rows (`512` active + `2` causal lookahead rows)
//                     at 2 beats/row (`n=0..3` on even beat, `n=4..7` on odd beat)
//
// Output Frame Format on `m_axis` (128 bits = 8 x int16 Q2.13/beat):
//   - `1,024` beats (`512` equalized Delay-Doppler rows x `2` beats/row = `4,096`
//     complex 16-QAM symbols = `8,192` int16 outputs), `m_axis_tlast` on beat `1023`,
//     with on-chip IEEE 802.3 streaming CRC-32 (`REG_STREAM_CRC32`) and cycle telemetry.
// =============================================================================

module otfs_axis_dma_top #(
    parameter integer C_S_AXI_ADDR_WIDTH = 8,
    parameter integer C_S_AXI_DATA_WIDTH = 32
)(
    input  wire                          aclk,
    input  wire                          aresetn,

    // 128-bit AXI4-Stream Slave (from Xilinx AXI_DMA MM2S)
    input  wire [127:0]                  s_axis_tdata,
    input  wire [15:0]                   s_axis_tkeep,
    input  wire                          s_axis_tvalid,
    output wire                          s_axis_tready,
    input  wire                          s_axis_tlast,

    // 128-bit AXI4-Stream Master (to Xilinx AXI_DMA S2MM)
    output wire [127:0]                  m_axis_tdata,
    output wire [15:0]                   m_axis_tkeep,
    output wire                          m_axis_tvalid,
    input  wire                          m_axis_tready,
    output wire                          m_axis_tlast,

    // AXI4-Lite Slave Control, Runtime 10-Byte Parameter Reprogramming, & Telemetry
    input  wire [C_S_AXI_ADDR_WIDTH-1:0] S_AXI_AWADDR,
    input  wire                          S_AXI_AWVALID,
    output reg                           S_AXI_AWREADY,
    input  wire [C_S_AXI_DATA_WIDTH-1:0] S_AXI_WDATA,
    input  wire [3:0]                    S_AXI_WSTRB,
    input  wire                          S_AXI_WVALID,
    output reg                           S_AXI_WREADY,
    output wire [1:0]                    S_AXI_BRESP,
    output reg                           S_AXI_BVALID,
    input  wire                          S_AXI_BREADY,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0] S_AXI_ARADDR,
    input  wire                          S_AXI_ARVALID,
    output reg                           S_AXI_ARREADY,
    output reg  [C_S_AXI_DATA_WIDTH-1:0] S_AXI_RDATA,
    output wire [1:0]                    S_AXI_RRESP,
    output reg                           S_AXI_RVALID,
    input  wire                          S_AXI_RREADY,

    // Physical AUP-ZU3 Bank 65 Status LEDs
    output wire [3:0]                    pl_led
);

    assign S_AXI_BRESP  = 2'b00;
    assign S_AXI_RRESP  = 2'b00;
    assign m_axis_tkeep = 16'hFFFF;

    // -------------------------------------------------------------------------
    // 1. Runtime-Programmable 10-Byte (5 x int16) Q2.13 Parameters & Frame Config
    // -------------------------------------------------------------------------
    reg signed [15:0] reg_p0_a1, reg_p1_a2, reg_p2_b2, reg_p3_t1, reg_p4_t2;
    reg [15:0]        cfg_out_beats;  // default 1024 (512 rows x 2 beats/row)
    reg               soft_clear_pulse;

    // 64-deep x 256-bit elastic output FIFO (stores full 8-symbol row = 2 x 128-bit beats)
    reg [255:0] fifo_mem256 [0:63];
    reg [5:0]   fifo_wptr;
    reg [5:0]   fifo_rptr;
    reg [6:0]   fifo_count;
    reg         fifo_half_sel;

    // Assert s_axis_tready whenever >= 24 free 256-bit row slots exist (absorbs 15-stage pipeline!)
    wire fifo_almost_full = (fifo_count >= 7'd40);
    assign s_axis_tready  = aresetn && (!fifo_almost_full);

    wire s_fire = s_axis_tvalid && s_axis_tready;
    wire m_fire = m_axis_tvalid && m_axis_tready;

    // -------------------------------------------------------------------------
    // 2. 1,036-Beat Frame Unpacker & 3-Row Sliding Window into `OTFS_ZAK_240DSP_DUT`
    // -------------------------------------------------------------------------
    reg [10:0]        frame_beat_idx;
    reg signed [15:0] w_lat_re [0:23];
    reg signed [15:0] w_lat_im [0:23];
    reg signed [15:0] g_lat_re [0:2];
    reg signed [15:0] g_lat_im [0:2];

    reg signed [15:0] half_lo_re [0:3];
    reg signed [15:0] half_lo_im [0:3];

    reg signed [15:0] win_r0_re [0:7];
    reg signed [15:0] win_r0_im [0:7];
    reg signed [15:0] win_r1_re [0:7];
    reg signed [15:0] win_r1_im [0:7];
    reg signed [15:0] win_r2_re [0:7];
    reg signed [15:0] win_r2_im [0:7];

    reg               dut_valid_in_r;

    integer k;
    wire [10:0] payload_beat = frame_beat_idx - 11'd8;
    wire [9:0]  zak_row_idx  = payload_beat[10:1]; // 0..513

    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            frame_beat_idx <= 11'd0;
            dut_valid_in_r <= 1'b0;
            for (k = 0; k < 24; k = k + 1) begin
                w_lat_re[k] <= 16'sd0;
                w_lat_im[k] <= 16'sd0;
            end
            for (k = 0; k < 3; k = k + 1) begin
                g_lat_re[k] <= 16'sd0;
                g_lat_im[k] <= 16'sd0;
            end
            for (k = 0; k < 4; k = k + 1) begin
                half_lo_re[k] <= 16'sd0;
                half_lo_im[k] <= 16'sd0;
            end
            for (k = 0; k < 8; k = k + 1) begin
                win_r0_re[k] <= 16'sd0; win_r0_im[k] <= 16'sd0;
                win_r1_re[k] <= 16'sd0; win_r1_im[k] <= 16'sd0;
                win_r2_re[k] <= 16'sd0; win_r2_im[k] <= 16'sd0;
            end
        end else begin
            dut_valid_in_r <= 1'b0;
            if (s_fire) begin
                if (frame_beat_idx < 11'd6) begin
                    // Beats 0..5: Latch 24 complex Rake weights w_rake[d=0..2, n=0..7]
                    w_lat_re[{frame_beat_idx[2:0], 2'd0}] <= $signed(s_axis_tdata[ 15:  0]);
                    w_lat_im[{frame_beat_idx[2:0], 2'd0}] <= $signed(s_axis_tdata[ 31: 16]);
                    w_lat_re[{frame_beat_idx[2:0], 2'd1}] <= $signed(s_axis_tdata[ 47: 32]);
                    w_lat_im[{frame_beat_idx[2:0], 2'd1}] <= $signed(s_axis_tdata[ 63: 48]);
                    w_lat_re[{frame_beat_idx[2:0], 2'd2}] <= $signed(s_axis_tdata[ 79: 64]);
                    w_lat_im[{frame_beat_idx[2:0], 2'd2}] <= $signed(s_axis_tdata[ 95: 80]);
                    w_lat_re[{frame_beat_idx[2:0], 2'd3}] <= $signed(s_axis_tdata[111: 96]);
                    w_lat_im[{frame_beat_idx[2:0], 2'd3}] <= $signed(s_axis_tdata[127:112]);
                end else if (frame_beat_idx == 11'd6) begin
                    // Beat 6: Latch 3 complex cyclic fractional-Doppler taps [g_m1, g_0, g_p1]
                    g_lat_re[0] <= $signed(s_axis_tdata[ 15:  0]);
                    g_lat_im[0] <= $signed(s_axis_tdata[ 31: 16]);
                    g_lat_re[1] <= $signed(s_axis_tdata[ 47: 32]);
                    g_lat_im[1] <= $signed(s_axis_tdata[ 63: 48]);
                    g_lat_re[2] <= $signed(s_axis_tdata[ 79: 64]);
                    g_lat_im[2] <= $signed(s_axis_tdata[ 95: 80]);
                end else if (frame_beat_idx >= 11'd8) begin
                    if (payload_beat[0] == 1'b0) begin
                        // Even payload beat: latch slots n = 0..3
                        half_lo_re[0] <= $signed(s_axis_tdata[ 15:  0]);
                        half_lo_im[0] <= $signed(s_axis_tdata[ 31: 16]);
                        half_lo_re[1] <= $signed(s_axis_tdata[ 47: 32]);
                        half_lo_im[1] <= $signed(s_axis_tdata[ 63: 48]);
                        half_lo_re[2] <= $signed(s_axis_tdata[ 79: 64]);
                        half_lo_im[2] <= $signed(s_axis_tdata[ 95: 80]);
                        half_lo_re[3] <= $signed(s_axis_tdata[111: 96]);
                        half_lo_im[3] <= $signed(s_axis_tdata[127:112]);
                    end else begin
                        // Odd payload beat: complete 8-slot Zak row & shift 3-row window!
                        for (k = 0; k < 8; k = k + 1) begin
                            win_r0_re[k] <= win_r1_re[k];
                            win_r0_im[k] <= win_r1_im[k];
                            win_r1_re[k] <= win_r2_re[k];
                            win_r1_im[k] <= win_r2_im[k];
                        end
                        for (k = 0; k < 4; k = k + 1) begin
                            win_r2_re[k] <= half_lo_re[k];
                            win_r2_im[k] <= half_lo_im[k];
                        end
                        win_r2_re[4] <= $signed(s_axis_tdata[ 15:  0]);
                        win_r2_im[4] <= $signed(s_axis_tdata[ 31: 16]);
                        win_r2_re[5] <= $signed(s_axis_tdata[ 47: 32]);
                        win_r2_im[5] <= $signed(s_axis_tdata[ 63: 48]);
                        win_r2_re[6] <= $signed(s_axis_tdata[ 79: 64]);
                        win_r2_im[6] <= $signed(s_axis_tdata[ 95: 80]);
                        win_r2_re[7] <= $signed(s_axis_tdata[111: 96]);
                        win_r2_im[7] <= $signed(s_axis_tdata[127:112]);

                        // Once 3 rows (zak_row_idx >= 2, i.e., rows 2..513 = 512 rows) are loaded, fire DUT!
                        if (zak_row_idx >= 10'd2) begin
                            dut_valid_in_r <= 1'b1;
                        end
                    end
                end

                if (s_axis_tlast || (frame_beat_idx == 11'd1035))
                    frame_beat_idx <= 11'd0;
                else
                    frame_beat_idx <= frame_beat_idx + 11'd1;
            end
        end
    end

    // -------------------------------------------------------------------------
    // 3. Simulink HDL Coder Generated 15-Stage 248-DSP Zak-OTFS Core (`II = 1`)
    // -------------------------------------------------------------------------
    wire               dut_ce_out;
    wire               dut_valid_out;
    wire signed [15:0] dut_xr0, dut_xr1, dut_xr2, dut_xr3, dut_xr4, dut_xr5, dut_xr6, dut_xr7;
    wire signed [15:0] dut_xi0, dut_xi1, dut_xi2, dut_xi3, dut_xi4, dut_xi5, dut_xi6, dut_xi7;

    OTFS_ZAK_240DSP_DUT u_otfs_zak_240dsp_core (
        .clk               (aclk),
        .reset             ((!aresetn) || soft_clear_pulse),
        .clk_enable        (1'b1),
        .valid_in          (dut_valid_in_r),
        .r0_re_s16_0       (win_r0_re[0]), .r0_re_s16_1 (win_r0_re[1]), .r0_re_s16_2 (win_r0_re[2]), .r0_re_s16_3 (win_r0_re[3]),
        .r0_re_s16_4       (win_r0_re[4]), .r0_re_s16_5 (win_r0_re[5]), .r0_re_s16_6 (win_r0_re[6]), .r0_re_s16_7 (win_r0_re[7]),
        .r0_im_s16_0       (win_r0_im[0]), .r0_im_s16_1 (win_r0_im[1]), .r0_im_s16_2 (win_r0_im[2]), .r0_im_s16_3 (win_r0_im[3]),
        .r0_im_s16_4       (win_r0_im[4]), .r0_im_s16_5 (win_r0_im[5]), .r0_im_s16_6 (win_r0_im[6]), .r0_im_s16_7 (win_r0_im[7]),
        .r1_re_s16_0       (win_r1_re[0]), .r1_re_s16_1 (win_r1_re[1]), .r1_re_s16_2 (win_r1_re[2]), .r1_re_s16_3 (win_r1_re[3]),
        .r1_re_s16_4       (win_r1_re[4]), .r1_re_s16_5 (win_r1_re[5]), .r1_re_s16_6 (win_r1_re[6]), .r1_re_s16_7 (win_r1_re[7]),
        .r1_im_s16_0       (win_r1_im[0]), .r1_im_s16_1 (win_r1_im[1]), .r1_im_s16_2 (win_r1_im[2]), .r1_im_s16_3 (win_r1_im[3]),
        .r1_im_s16_4       (win_r1_im[4]), .r1_im_s16_5 (win_r1_im[5]), .r1_im_s16_6 (win_r1_im[6]), .r1_im_s16_7 (win_r1_im[7]),
        .r2_re_s16_0       (win_r2_re[0]), .r2_re_s16_1 (win_r2_re[1]), .r2_re_s16_2 (win_r2_re[2]), .r2_re_s16_3 (win_r2_re[3]),
        .r2_re_s16_4       (win_r2_re[4]), .r2_re_s16_5 (win_r2_re[5]), .r2_re_s16_6 (win_r2_re[6]), .r2_re_s16_7 (win_r2_re[7]),
        .r2_im_s16_0       (win_r2_im[0]), .r2_im_s16_1 (win_r2_im[1]), .r2_im_s16_2 (win_r2_im[2]), .r2_im_s16_3 (win_r2_im[3]),
        .r2_im_s16_4       (win_r2_im[4]), .r2_im_s16_5 (win_r2_im[5]), .r2_im_s16_6 (win_r2_im[6]), .r2_im_s16_7 (win_r2_im[7]),
        .w_rake_re_s16_0   (w_lat_re[0]),  .w_rake_re_s16_1  (w_lat_re[1]),  .w_rake_re_s16_2  (w_lat_re[2]),  .w_rake_re_s16_3  (w_lat_re[3]),
        .w_rake_re_s16_4   (w_lat_re[4]),  .w_rake_re_s16_5  (w_lat_re[5]),  .w_rake_re_s16_6  (w_lat_re[6]),  .w_rake_re_s16_7  (w_lat_re[7]),
        .w_rake_re_s16_8   (w_lat_re[8]),  .w_rake_re_s16_9  (w_lat_re[9]),  .w_rake_re_s16_10 (w_lat_re[10]), .w_rake_re_s16_11 (w_lat_re[11]),
        .w_rake_re_s16_12  (w_lat_re[12]), .w_rake_re_s16_13 (w_lat_re[13]), .w_rake_re_s16_14 (w_lat_re[14]), .w_rake_re_s16_15 (w_lat_re[15]),
        .w_rake_re_s16_16  (w_lat_re[16]), .w_rake_re_s16_17 (w_lat_re[17]), .w_rake_re_s16_18 (w_lat_re[18]), .w_rake_re_s16_19 (w_lat_re[19]),
        .w_rake_re_s16_20  (w_lat_re[20]), .w_rake_re_s16_21 (w_lat_re[21]), .w_rake_re_s16_22 (w_lat_re[22]), .w_rake_re_s16_23 (w_lat_re[23]),
        .w_rake_im_s16_0   (w_lat_im[0]),  .w_rake_im_s16_1  (w_lat_im[1]),  .w_rake_im_s16_2  (w_lat_im[2]),  .w_rake_im_s16_3  (w_lat_im[3]),
        .w_rake_im_s16_4   (w_lat_im[4]),  .w_rake_im_s16_5  (w_lat_im[5]),  .w_rake_im_s16_6  (w_lat_im[6]),  .w_rake_im_s16_7  (w_lat_im[7]),
        .w_rake_im_s16_8   (w_lat_im[8]),  .w_rake_im_s16_9  (w_lat_im[9]),  .w_rake_im_s16_10 (w_lat_im[10]), .w_rake_im_s16_11 (w_lat_im[11]),
        .w_rake_im_s16_12  (w_lat_im[12]), .w_rake_im_s16_13 (w_lat_im[13]), .w_rake_im_s16_14 (w_lat_im[14]), .w_rake_im_s16_15 (w_lat_im[15]),
        .w_rake_im_s16_16  (w_lat_im[16]), .w_rake_im_s16_17 (w_lat_im[17]), .w_rake_im_s16_18 (w_lat_im[18]), .w_rake_im_s16_19 (w_lat_im[19]),
        .w_rake_im_s16_20  (w_lat_im[20]), .w_rake_im_s16_21 (w_lat_im[21]), .w_rake_im_s16_22 (w_lat_im[22]), .w_rake_im_s16_23 (w_lat_im[23]),
        .g_cyc_re_s16_0    (g_lat_re[0]),  .g_cyc_re_s16_1   (g_lat_re[1]),  .g_cyc_re_s16_2   (g_lat_re[2]),
        .g_cyc_im_s16_0    (g_lat_im[0]),  .g_cyc_im_s16_1   (g_lat_im[1]),  .g_cyc_im_s16_2   (g_lat_im[2]),
        .params_q13_s16_0  (reg_p0_a1),
        .params_q13_s16_1  (reg_p1_a2),
        .params_q13_s16_2  (reg_p2_b2),
        .params_q13_s16_3  (reg_p3_t1),
        .params_q13_s16_4  (reg_p4_t2),
        .ce_out            (dut_ce_out),
        .valid_out         (dut_valid_out),
        .x_dd_hat_re_s16_0 (dut_xr0), .x_dd_hat_re_s16_1 (dut_xr1), .x_dd_hat_re_s16_2 (dut_xr2), .x_dd_hat_re_s16_3 (dut_xr3),
        .x_dd_hat_re_s16_4 (dut_xr4), .x_dd_hat_re_s16_5 (dut_xr5), .x_dd_hat_re_s16_6 (dut_xr6), .x_dd_hat_re_s16_7 (dut_xr7),
        .x_dd_hat_im_s16_0 (dut_xi0), .x_dd_hat_im_s16_1 (dut_xi1), .x_dd_hat_im_s16_2 (dut_xi2), .x_dd_hat_im_s16_3 (dut_xi3),
        .x_dd_hat_im_s16_4 (dut_xi4), .x_dd_hat_im_s16_5 (dut_xi5), .x_dd_hat_im_s16_6 (dut_xi6), .x_dd_hat_im_s16_7 (dut_xi7)
    );

    wire [127:0] dut_lo_128 = {dut_xi3, dut_xr3, dut_xi2, dut_xr2, dut_xi1, dut_xr1, dut_xi0, dut_xr0};
    wire [127:0] dut_hi_128 = {dut_xi7, dut_xr7, dut_xi6, dut_xr6, dut_xi5, dut_xr5, dut_xi4, dut_xr4};
    wire [255:0] dut_row_256 = {dut_hi_128, dut_lo_128};

    // -------------------------------------------------------------------------
    // 4. 64-Deep x 256-Bit Elastic Output FIFO -> 2x128-Bit `m_axis` Serializer
    // -------------------------------------------------------------------------
    reg [15:0] pkt_out_cnt;
    wire [255:0] cur_row_256 = fifo_mem256[fifo_rptr];
    assign m_axis_tvalid = (fifo_count != 7'd0);
    assign m_axis_tdata  = fifo_half_sel ? cur_row_256[255:128] : cur_row_256[127:0];
    assign m_axis_tlast  = m_axis_tvalid && (pkt_out_cnt == (cfg_out_beats - 16'd1));

    wire fifo_push = dut_valid_out && (fifo_count < 7'd64);
    wire fifo_pop  = m_fire && (fifo_half_sel == 1'b1);

    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            fifo_wptr     <= 6'd0;
            fifo_rptr     <= 6'd0;
            fifo_count    <= 7'd0;
            fifo_half_sel <= 1'b0;
            pkt_out_cnt   <= 16'd0;
        end else begin
            if (fifo_push) begin
                fifo_mem256[fifo_wptr] <= dut_row_256;
                fifo_wptr <= fifo_wptr + 6'd1;
            end
            if (m_fire) begin
                fifo_half_sel <= ~fifo_half_sel;
                if (fifo_half_sel == 1'b1) begin
                    fifo_rptr <= fifo_rptr + 6'd1;
                end
                if (pkt_out_cnt == (cfg_out_beats - 16'd1))
                    pkt_out_cnt <= 16'd0;
                else
                    pkt_out_cnt <= pkt_out_cnt + 16'd1;
            end
            case ({fifo_push, fifo_pop})
                2'b10: fifo_count <= fifo_count + 7'd1;
                2'b01: fifo_count <= fifo_count - 7'd1;
                default: fifo_count <= fifo_count;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // 5. Hardware Frame Cycle Counter, Beat Telemetry, & IEEE 802.3 CRC-32
    // -------------------------------------------------------------------------
    function [31:0] next_crc32_128b;
        input [31:0]  crc_in;
        input [127:0] data_128;
        reg   [31:0]  c;
        reg   [7:0]   b_val;
        integer       bi, ki;
        begin
            c = crc_in;
            for (bi = 0; bi < 16; bi = bi + 1) begin
                b_val = data_128[bi*8 +: 8];
                c = c ^ {24'd0, b_val};
                for (ki = 0; ki < 8; ki = ki + 1) begin
                    if (c[0])
                        c = (c >> 1) ^ 32'hEDB88320;
                    else
                        c = (c >> 1);
                end
            end
            next_crc32_128b = c;
        end
    endfunction

    reg [31:0] in_beats_cnt;
    reg [31:0] out_beats_cnt;
    reg [31:0] active_cycles_cnt;
    reg        frame_timer_running;
    reg        frame_done_sticky;
    reg [31:0] crc32_state;

    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            in_beats_cnt        <= 32'd0;
            out_beats_cnt       <= 32'd0;
            active_cycles_cnt   <= 32'd0;
            frame_timer_running <= 1'b0;
            frame_done_sticky   <= 1'b0;
            crc32_state         <= 32'hFFFF_FFFF;
        end else begin
            if (s_fire) begin
                in_beats_cnt <= in_beats_cnt + 32'd1;
                if (!frame_timer_running && !frame_done_sticky) begin
                    frame_timer_running <= 1'b1;
                    active_cycles_cnt   <= 32'd1;
                end
            end

            if (frame_timer_running) begin
                if (m_fire && m_axis_tlast) begin
                    frame_timer_running <= 1'b0;
                    frame_done_sticky   <= 1'b1;
                end else if (!(s_fire && (in_beats_cnt == 32'd0))) begin
                    active_cycles_cnt   <= active_cycles_cnt + 32'd1;
                end
            end

            if (m_fire) begin
                out_beats_cnt <= out_beats_cnt + 32'd1;
                crc32_state   <= next_crc32_128b(crc32_state, m_axis_tdata);
            end
        end
    end

    wire [31:0] stream_crc32_final = ~crc32_state;

    // -------------------------------------------------------------------------
    // 6. AXI4-Lite Slave Register Map (@ 0x8000_0000)
    // -------------------------------------------------------------------------
    reg [C_S_AXI_ADDR_WIDTH-1:0] awaddr_lat;
    reg                          aw_got;
    reg [C_S_AXI_DATA_WIDTH-1:0] wdata_lat;
    reg                          w_got;

    always @(posedge aclk) begin
        if (!aresetn) begin
            S_AXI_AWREADY    <= 1'b0;
            S_AXI_WREADY     <= 1'b0;
            S_AXI_BVALID     <= 1'b0;
            S_AXI_ARREADY    <= 1'b0;
            S_AXI_RVALID     <= 1'b0;
            S_AXI_RDATA      <= 32'd0;
            aw_got           <= 1'b0;
            w_got            <= 1'b0;
            awaddr_lat       <= {C_S_AXI_ADDR_WIDTH{1'b0}};
            wdata_lat        <= 32'd0;
            soft_clear_pulse <= 1'b0;
            cfg_out_beats    <= 16'd1024;
            reg_p0_a1        <= 16'sd8831;
            reg_p1_a2        <= 16'sd14000;
            reg_p2_b2        <= -16'sd4096;
            reg_p3_t1        <= 16'sd5500;
            reg_p4_t2        <= 16'sd7385;
        end else begin
            soft_clear_pulse <= 1'b0;
            S_AXI_AWREADY    <= 1'b0;
            S_AXI_WREADY     <= 1'b0;

            if (S_AXI_AWVALID && !aw_got && !S_AXI_BVALID) begin
                S_AXI_AWREADY <= 1'b1;
                awaddr_lat    <= S_AXI_AWADDR;
                aw_got        <= 1'b1;
            end
            if (S_AXI_WVALID && !w_got && !S_AXI_BVALID) begin
                S_AXI_WREADY <= 1'b1;
                wdata_lat    <= S_AXI_WDATA;
                w_got        <= 1'b1;
            end

            if (aw_got && w_got && !S_AXI_BVALID) begin
                case (awaddr_lat[7:2])
                    6'h00: soft_clear_pulse <= wdata_lat[0];
                    6'h02: cfg_out_beats    <= wdata_lat[15:0];
                    6'h08: begin reg_p0_a1 <= $signed(wdata_lat[15:0]); reg_p1_a2 <= $signed(wdata_lat[31:16]); end
                    6'h09: begin reg_p2_b2 <= $signed(wdata_lat[15:0]); reg_p3_t1 <= $signed(wdata_lat[31:16]); end
                    6'h0A: begin reg_p4_t2 <= $signed(wdata_lat[15:0]); end
                    default: ;
                endcase
                aw_got       <= 1'b0;
                w_got        <= 1'b0;
                S_AXI_BVALID <= 1'b1;
            end else if (S_AXI_BVALID && S_AXI_BREADY) begin
                S_AXI_BVALID <= 1'b0;
            end

            S_AXI_ARREADY <= 1'b0;
            if (S_AXI_ARVALID && !S_AXI_RVALID && !S_AXI_ARREADY) begin
                S_AXI_ARREADY <= 1'b1;
                S_AXI_RVALID  <= 1'b1;
                case (S_AXI_ARADDR[7:2])
                    6'h00: S_AXI_RDATA <= 32'd0;
                    6'h01: S_AXI_RDATA <= {17'd0, fifo_count, 5'd0, frame_done_sticky, s_axis_tready, frame_timer_running};
                    6'h02: S_AXI_RDATA <= {16'd0, cfg_out_beats};
                    6'h03: S_AXI_RDATA <= active_cycles_cnt;
                    6'h04: S_AXI_RDATA <= 32'h07F5_1050;
                    6'h05: S_AXI_RDATA <= in_beats_cnt;
                    6'h06: S_AXI_RDATA <= out_beats_cnt;
                    6'h07: S_AXI_RDATA <= stream_crc32_final;
                    6'h08: S_AXI_RDATA <= {reg_p1_a2, reg_p0_a1};
                    6'h09: S_AXI_RDATA <= {reg_p3_t1, reg_p2_b2};
                    6'h0A: S_AXI_RDATA <= {16'd0, reg_p4_t2};
                    default: S_AXI_RDATA <= 32'hDEAD_BEEF;
                endcase
            end else if (S_AXI_RVALID && S_AXI_RREADY) begin
                S_AXI_RVALID <= 1'b0;
            end
        end
    end

    reg [23:0] hb_cnt;
    always @(posedge aclk) begin
        if (!aresetn) hb_cnt <= 24'd0;
        else          hb_cnt <= hb_cnt + 24'd1;
    end
    assign pl_led = {hb_cnt[23], frame_done_sticky, frame_timer_running, (stream_crc32_final != 32'd0)};

endmodule
