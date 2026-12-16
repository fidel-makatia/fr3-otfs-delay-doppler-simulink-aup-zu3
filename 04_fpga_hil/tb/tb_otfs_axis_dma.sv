`timescale 1ns / 1ps
// =============================================================================
// Independent Vivado `xsim` Cycle-Accurate RTL Testbench for `otfs_axis_dma_top`
// Verifies 100% bit-exact parity (`0 / 8,192` mismatches) against Stage 2 Python
// golden Delay-Doppler vectors under AXI4-Stream `m_axis_tready` backpressure.
// =============================================================================

module tb_otfs_axis_dma;

    reg          aclk = 1'b0;
    always #4.0  aclk = ~aclk; // 125.0 MHz testbench clock

    reg          aresetn = 1'b0;

    reg  [127:0] s_axis_tdata  = 128'd0;
    reg  [15:0]  s_axis_tkeep  = 16'hFFFF;
    reg          s_axis_tvalid = 1'b0;
    wire         s_axis_tready;
    reg          s_axis_tlast  = 1'b0;

    wire [127:0] m_axis_tdata;
    wire [15:0]  m_axis_tkeep;
    wire         m_axis_tvalid;
    reg          m_axis_tready = 1'b1;
    wire         m_axis_tlast;

    reg  [7:0]   S_AXI_AWADDR  = 8'd0;
    reg          S_AXI_AWVALID = 1'b0;
    wire         S_AXI_AWREADY;
    reg  [31:0]  S_AXI_WDATA   = 32'd0;
    reg  [3:0]   S_AXI_WSTRB   = 4'hF;
    reg          S_AXI_WVALID  = 1'b0;
    wire         S_AXI_WREADY;
    wire [1:0]   S_AXI_BRESP;
    wire         S_AXI_BVALID;
    reg          S_AXI_BREADY  = 1'b1;
    reg  [7:0]   S_AXI_ARADDR  = 8'd0;
    reg          S_AXI_ARVALID = 1'b0;
    wire         S_AXI_ARREADY;
    wire [31:0]  S_AXI_RDATA;
    wire [1:0]   S_AXI_RRESP;
    wire         S_AXI_RVALID;
    reg          S_AXI_RREADY  = 1'b1;
    wire [3:0]   pl_led;

    otfs_axis_dma_top dut (
        .aclk          (aclk),
        .aresetn       (aresetn),
        .s_axis_tdata  (s_axis_tdata),
        .s_axis_tkeep  (s_axis_tkeep),
        .s_axis_tvalid (s_axis_tvalid),
        .s_axis_tready (s_axis_tready),
        .s_axis_tlast  (s_axis_tlast),
        .m_axis_tdata  (m_axis_tdata),
        .m_axis_tkeep  (m_axis_tkeep),
        .m_axis_tvalid (m_axis_tvalid),
        .m_axis_tready (m_axis_tready),
        .m_axis_tlast  (m_axis_tlast),
        .S_AXI_AWADDR  (S_AXI_AWADDR),
        .S_AXI_AWVALID (S_AXI_AWVALID),
        .S_AXI_AWREADY (S_AXI_AWREADY),
        .S_AXI_WDATA   (S_AXI_WDATA),
        .S_AXI_WSTRB   (S_AXI_WSTRB),
        .S_AXI_WVALID  (S_AXI_WVALID),
        .S_AXI_WREADY  (S_AXI_WREADY),
        .S_AXI_BRESP   (S_AXI_BRESP),
        .S_AXI_BVALID  (S_AXI_BVALID),
        .S_AXI_BREADY  (S_AXI_BREADY),
        .S_AXI_ARADDR  (S_AXI_ARADDR),
        .S_AXI_ARVALID (S_AXI_ARVALID),
        .S_AXI_ARREADY (S_AXI_ARREADY),
        .S_AXI_RDATA   (S_AXI_RDATA),
        .S_AXI_RRESP   (S_AXI_RRESP),
        .S_AXI_RVALID  (S_AXI_RVALID),
        .S_AXI_RREADY  (S_AXI_RREADY),
        .pl_led        (pl_led)
    );

    task automatic axi_write(input [7:0] addr, input [31:0] data);
        begin
            @(posedge aclk);
            S_AXI_AWADDR  <= addr;
            S_AXI_AWVALID <= 1'b1;
            S_AXI_WDATA   <= data;
            S_AXI_WVALID  <= 1'b1;
            wait (S_AXI_AWREADY || S_AXI_WREADY);
            @(posedge aclk);
            S_AXI_AWVALID <= 1'b0;
            S_AXI_WVALID  <= 1'b0;
            wait (S_AXI_BVALID);
            @(posedge aclk);
        end
    endtask

    task automatic axi_read(input [7:0] addr, output [31:0] data);
        begin
            @(posedge aclk);
            S_AXI_ARADDR  <= addr;
            S_AXI_ARVALID <= 1'b1;
            wait (S_AXI_ARREADY);
            @(posedge aclk);
            S_AXI_ARVALID <= 1'b0;
            wait (S_AXI_RVALID);
            data = S_AXI_RDATA;
            @(posedge aclk);
        end
    endtask

    integer fd_p, fd_tx, fd_rx, rc, i, c;
    string  hdr_line, pname;
    real    fval;
    int     p_q13 [0:4];
    shortint tx_mem [0:1035][0:7];
    shortint rx_gold[0:1023][0:7];
    shortint got_w;
    int     rx_beat = 0;
    int     mismatches = 0;
    logic [31:0] act_cyc, stream_crc, sig_val;

    // Periodic backpressure injection on m_axis_tready
    int bp_cnt = 0;
    always @(posedge aclk) begin
        bp_cnt <= bp_cnt + 1;
        m_axis_tready <= ((bp_cnt % 11) != 7);
    end

    always @(posedge aclk) begin
        if (aresetn && m_axis_tvalid && m_axis_tready) begin
            for (c = 0; c < 8; c = c + 1) begin
                got_w = shortint'(m_axis_tdata[c*16 +: 16]);
                if (got_w !== rx_gold[rx_beat][c]) begin
                    if (mismatches < 10)
                        $display("[MISMATCH] beat=%0d word=%0d got=%0d exp=%0d", rx_beat, c, got_w, rx_gold[rx_beat][c]);
                    mismatches = mismatches + 1;
                end
            end
            rx_beat = rx_beat + 1;
        end
    end

    initial begin
        fd_p = $fopen("../02_sionna_otfs/export/otfs_du_learned_params_q13.csv", "r");
        if (fd_p == 0) $fatal(1, "Cannot open otfs_du_learned_params_q13.csv");
        rc = $fgets(hdr_line, fd_p);
        for (i = 0; i < 5; i = i + 1) begin
            while ($fgetc(fd_p) != ",") begin end
            rc = $fscanf(fd_p, "%d,%f\n", p_q13[i], fval);
        end
        $fclose(fd_p);

        fd_tx = $fopen("../02_sionna_otfs/export/axis_dma_otfs_tx_1036x8_s16.csv", "r");
        if (fd_tx == 0) $fatal(1, "Cannot open axis_dma_otfs_tx_1036x8_s16.csv");
        for (i = 0; i < 1036; i = i + 1) begin
            rc = $fscanf(fd_tx, "%d,%d,%d,%d,%d,%d,%d,%d\n",
                tx_mem[i][0], tx_mem[i][1], tx_mem[i][2], tx_mem[i][3],
                tx_mem[i][4], tx_mem[i][5], tx_mem[i][6], tx_mem[i][7]);
        end
        $fclose(fd_tx);

        fd_rx = $fopen("../02_sionna_otfs/export/golden_otfs_dd_rx_1024x8_s16.csv", "r");
        if (fd_rx == 0) $fatal(1, "Cannot open golden_otfs_dd_rx_1024x8_s16.csv");
        for (i = 0; i < 1024; i = i + 1) begin
            rc = $fscanf(fd_rx, "%d,%d,%d,%d,%d,%d,%d,%d\n",
                rx_gold[i][0], rx_gold[i][1], rx_gold[i][2], rx_gold[i][3],
                rx_gold[i][4], rx_gold[i][5], rx_gold[i][6], rx_gold[i][7]);
        end
        $fclose(fd_rx);

        repeat (10) @(posedge aclk);
        aresetn <= 1'b1;
        repeat (5) @(posedge aclk);

        // Program 5 learned Q2.13 parameters via AXI4-Lite
        axi_write(8'h20, {16'(p_q13[1]), 16'(p_q13[0])});
        axi_write(8'h24, {16'(p_q13[3]), 16'(p_q13[2])});
        axi_write(8'h28, {16'd0,         16'(p_q13[4])});
        axi_write(8'h08, 32'd1024);
        axi_write(8'h00, 32'd1); // soft clear pulse

        repeat (4) @(posedge aclk);

        // Stream all 1,036 input beats over 128-bit AXI4-Stream
        for (i = 0; i < 1036; i = i + 1) begin
            s_axis_tdata  <= {
                16'(tx_mem[i][7]), 16'(tx_mem[i][6]), 16'(tx_mem[i][5]), 16'(tx_mem[i][4]),
                16'(tx_mem[i][3]), 16'(tx_mem[i][2]), 16'(tx_mem[i][1]), 16'(tx_mem[i][0])
            };
            s_axis_tvalid <= 1'b1;
            s_axis_tlast  <= (i == 1035);
            @(posedge aclk);
            while (!s_axis_tready) @(posedge aclk);
        end
        s_axis_tvalid <= 1'b0;
        s_axis_tlast  <= 1'b0;

        wait (rx_beat == 1024);
        repeat (10) @(posedge aclk);

        axi_read(8'h10, sig_val);
        axi_read(8'h0C, act_cyc);
        axi_read(8'h1C, stream_crc);

        $display("[XSIM-OTFS] Signature=0x%08X | ActiveCycles=%0d | StreamCRC32=0x%08X | Mismatches=%0d / 8192",
            sig_val, act_cyc, stream_crc, mismatches);
        if (mismatches != 0) $fatal(1, "RTL bit-exact verification FAILED!");
        $finish;
    end

endmodule
