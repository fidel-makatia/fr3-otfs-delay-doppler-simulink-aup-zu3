%% ========================================================================
%  Project #2 (Repo #6): Extreme-Mobility (250 km/h) 6G FR3 (10.50 GHz)
%  Zak-OTFS vs. 5G NR CP-OFDM & 240-DSP Deep-Unfolded Delay-Doppler
%  Hardware Receiver (`OTFS_ZAK_240DSP_DUT`) — Programmatic Simulink + RTL
%  ========================================================================
%  Hardware Datapath Architecture (`OTFS_ZAK_240DSP_DUT`):
%    - Precision      : Q2.13 signed 16-bit fixed-point (`fixdt(1,16,0)`, 1.0 = 8192)
%    - Pipeline Depth : 15 synchronous register stages (`PREG`-pipelined), II = 1
%                       (processes 1 complete 8-Doppler-bin row = 8 complex 16-QAM
%                       OTFS symbols per clock cycle!)
%    - Hardware DSPs  : 240 dynamic signed 16x16 multipliers + 8 SFFT twiddle
%                       multipliers (~240-248 `DSP48E2` slices = 66.7%-68.9% of
%                       Zynq UltraScale+ XCZU3EG):
%                         * 96 DSPs: `Zak_3Tap_Rake_96DSP` (3-tap time-varying multipath combiner)
%                         *  8 DSPs: `SFFT_8PT_Unitary` (3-stage Cooley-Tukey 8-pt Zak-Doppler FFT)
%                         * 16 DSPs: `L1_Init_SoftBox_16DSP` (`alpha1` + `Psi_tau1`)
%                         * 96 DSPs: `L2_CyclicDoppler_96DSP` (3-tap cyclic fractional-Doppler MV)
%                         * 32 DSPs: `L2_MomResUpd_32DSP` (`alpha2` residual + `beta2` momentum + `Psi_tau2`)
%    - Verification   : Simulates all 512 delay rows x 8 Doppler slots = 4,096 16-QAM
%                       symbols (8,192 int16 I/Q outputs = 16,384 Gray-coded bits) at
%                       250 km/h and asserts 0 / 8,192 bit-exact mismatches vs. Python.
%  ========================================================================

clear; clc; close all;

projRoot  = fileparts(fileparts(mfilename('fullpath')));
sionnaDir = fullfile(projRoot, '02_sionna_otfs', 'export');
workDir   = fullfile(projRoot, '03_simulink_rtl');
exportDir = fullfile(workDir, 'export');
hdlDir    = fullfile(workDir, 'hdlsrc');
if ~exist(exportDir, 'dir'), mkdir(exportDir); end
if ~exist(hdlDir, 'dir'),    mkdir(hdlDir);    end
cd(workDir);

fprintf('[Simulink-OTFS] Loading Stage 2 250 km/h Q2.13 AXI-DMA stream & golden Delay-Doppler outputs...\n');
paramTbl = readtable(fullfile(sionnaDir, 'otfs_du_learned_params_q13.csv'));
axisTx   = int16(readmatrix(fullfile(sionnaDir, 'axis_dma_otfs_tx_1036x8_s16.csv')));
goldRx   = int16(readmatrix(fullfile(sionnaDir, 'golden_otfs_dd_rx_1024x8_s16.csv')));

M_DELAY = 512;
assert(size(axisTx, 1) == 1036 && size(axisTx, 2) == 8, 'Unexpected axisTx shape');
assert(size(goldRx, 1) == 1024 && size(goldRx, 2) == 8, 'Unexpected goldRx shape');

params_q13_vec = int16(paramTbl.q13_int16(1:5)).'; % [1 x 5]: [alpha1, alpha2, beta2, tau1, tau2]

%% 1. Unpack 128-bit AXI4-Stream OTFS Frame Header & 514 Zak Rows into II=1 Time-Series
w_re_vec = int16(zeros(1, 24));
w_im_vec = int16(zeros(1, 24));
for d = 0:2
    for half = 0:1
        bRow = axisTx(d*2 + half + 1, :);
        for c = 0:3
            idx24 = d*8 + half*4 + c + 1;
            w_re_vec(idx24) = bRow(2*c + 1);
            w_im_vec(idx24) = bRow(2*c + 2);
        end
    end
end

g_re_vec = int16([axisTx(7, 1), axisTx(7, 3), axisTx(7, 5)]);
g_im_vec = int16([axisTx(7, 2), axisTx(7, 4), axisTx(7, 6)]);

r_pad_re = int16(zeros(M_DELAY + 2, 8));
r_pad_im = int16(zeros(M_DELAY + 2, 8));
for l_i = 0:(M_DELAY + 1)
    b0 = axisTx(8 + l_i*2 + 1, :);
    b1 = axisTx(8 + l_i*2 + 2, :);
    r_pad_re(l_i + 1, :) = [b0([1 3 5 7]), b1([1 3 5 7])];
    r_pad_im(l_i + 1, :) = [b0([2 4 6 8]), b1([2 4 6 8])];
end

gold_dd_re = int16(zeros(M_DELAY, 8));
gold_dd_im = int16(zeros(M_DELAY, 8));
for l_i = 0:(M_DELAY - 1)
    b0 = goldRx(l_i*2 + 1, :);
    b1 = goldRx(l_i*2 + 2, :);
    gold_dd_re(l_i + 1, :) = [b0([1 3 5 7]), b1([1 3 5 7])];
    gold_dd_im(l_i + 1, :) = [b0([2 4 6 8]), b1([2 4 6 8])];
end

nFlush = 35;
nTotal = M_DELAY + nFlush;
tVec   = (0:nTotal-1)';

valIn = false(nTotal, 1);
r0rIn = int16(zeros(nTotal, 8)); r0iIn = int16(zeros(nTotal, 8));
r1rIn = int16(zeros(nTotal, 8)); r1iIn = int16(zeros(nTotal, 8));
r2rIn = int16(zeros(nTotal, 8)); r2iIn = int16(zeros(nTotal, 8));

valIn(1:M_DELAY)    = true;
r0rIn(1:M_DELAY, :) = r_pad_re(1:M_DELAY, :);
r0iIn(1:M_DELAY, :) = r_pad_im(1:M_DELAY, :);
r1rIn(1:M_DELAY, :) = r_pad_re(2:M_DELAY+1, :);
r1iIn(1:M_DELAY, :) = r_pad_im(2:M_DELAY+1, :);
r2rIn(1:M_DELAY, :) = r_pad_re(3:M_DELAY+2, :);
r2iIn(1:M_DELAY, :) = r_pad_im(3:M_DELAY+2, :);

wrIn  = repmat(w_re_vec, nTotal, 1);
wiIn  = repmat(w_im_vec, nTotal, 1);
grIn  = repmat(g_re_vec, nTotal, 1);
giIn  = repmat(g_im_vec, nTotal, 1);
parIn = repmat(params_q13_vec, nTotal, 1);

ts_valid  = timeseries(valIn, tVec);
ts_r0r    = timeseries(fi(r0rIn, 1, 16, 0), tVec);
ts_r0i    = timeseries(fi(r0iIn, 1, 16, 0), tVec);
ts_r1r    = timeseries(fi(r1rIn, 1, 16, 0), tVec);
ts_r1i    = timeseries(fi(r1iIn, 1, 16, 0), tVec);
ts_r2r    = timeseries(fi(r2rIn, 1, 16, 0), tVec);
ts_r2i    = timeseries(fi(r2iIn, 1, 16, 0), tVec);
ts_wr     = timeseries(fi(wrIn,  1, 16, 0), tVec);
ts_wi     = timeseries(fi(wiIn,  1, 16, 0), tVec);
ts_gr     = timeseries(fi(grIn,  1, 16, 0), tVec);
ts_gi     = timeseries(fi(giIn,  1, 16, 0), tVec);
ts_params = timeseries(fi(parIn, 1, 16, 0), tVec);

%% 2. Programmatically Build Hierarchical 240-DSP Simulink Model (`otfs_zak_sfft_240dsp.slx`)
mdl = 'otfs_zak_sfft_240dsp';
if bdIsLoaded(mdl), close_system(mdl, 0); end
slxPath = fullfile(workDir, [mdl '.slx']);
if exist(slxPath, 'file'), delete(slxPath); end

new_system(mdl);
load_system(mdl);

set_param(mdl, ...
    'SolverType', 'Fixed-step', ...
    'Solver', 'FixedStepDiscrete', ...
    'FixedStep', '1', ...
    'StartTime', '0', ...
    'StopTime', num2str(nTotal - 1), ...
    'SingleTaskRateTransMsg', 'none', ...
    'AlgebraicLoopMsg', 'error');

try
    hdlsetup(mdl);
catch
end
set_param(mdl, 'StopTime', num2str(nTotal - 1), 'FixedStep', '1');

inSpecs = {
    'stim_valid',  'ts_valid',  'valid_in';
    'stim_r0r',    'ts_r0r',    'r0_re_s16';
    'stim_r0i',    'ts_r0i',    'r0_im_s16';
    'stim_r1r',    'ts_r1r',    'r1_re_s16';
    'stim_r1i',    'ts_r1i',    'r1_im_s16';
    'stim_r2r',    'ts_r2r',    'r2_re_s16';
    'stim_r2i',    'ts_r2i',    'r2_im_s16';
    'stim_wr',     'ts_wr',     'w_rake_re_s16';
    'stim_wi',     'ts_wi',     'w_rake_im_s16';
    'stim_gr',     'ts_gr',     'g_cyc_re_s16';
    'stim_gi',     'ts_gi',     'g_cyc_im_s16';
    'stim_params', 'ts_params', 'params_q13_s16';
};

dut = [mdl '/OTFS_ZAK_240DSP_DUT'];
add_block('simulink/Ports & Subsystems/Subsystem', dut, 'Position', [280, 35, 650, 620]);
Simulink.SubSystem.deleteContents(dut);

for k = 1:size(inSpecs, 1)
    yTop = 35 + 48*(k-1);
    add_block('simulink/Sources/From Workspace', [mdl '/' inSpecs{k,1}], ...
        'VariableName', inSpecs{k,2}, ...
        'SampleTime', '1', ...
        'Interpolate', 'off', ...
        'OutputAfterFinalValue', 'Holding final value', ...
        'Position', [40, yTop, 175, yTop+26]);
    add_block('simulink/Sources/In1', [dut '/' inSpecs{k,3}], ...
        'Position', [25, yTop, 60, yTop+18]);
end

% Extract 5 runtime-programmable Q2.13 parameters: [a1, a2, b2, t1, t2]
pNames = {'p_a1', 'p_a2', 'p_b2', 'p_t1', 'p_t2'};
for idx = 1:5
    bName = [dut '/' pNames{idx}];
    add_block('simulink/Signal Routing/Selector', bName, ...
        'InputPortWidth', '5', ...
        'IndexOptions', 'Index vector (dialog)', ...
        'Indices', num2str(idx), ...
        'Position', [115, 620 + 38*(idx-1), 160, 646 + 38*(idx-1)]);
    add_line(dut, 'params_q13_s16/1', [pNames{idx} '/1'], 'autorouting', 'on');
end

% Concatenate 3 sliding Zak delay rows into [24]-element vectors for 96-DSP Rake
add_block('simulink/Signal Routing/Mux', [dut '/Mux_r24_re'], 'Inputs', '3', 'Position', [130, 95, 140, 175]);
add_block('simulink/Signal Routing/Mux', [dut '/Mux_r24_im'], 'Inputs', '3', 'Position', [130, 195, 140, 275]);
add_line(dut, 'r0_re_s16/1', 'Mux_r24_re/1', 'autorouting', 'on');
add_line(dut, 'r1_re_s16/1', 'Mux_r24_re/2', 'autorouting', 'on');
add_line(dut, 'r2_re_s16/1', 'Mux_r24_re/3', 'autorouting', 'on');
add_line(dut, 'r0_im_s16/1', 'Mux_r24_im/1', 'autorouting', 'on');
add_line(dut, 'r1_im_s16/1', 'Mux_r24_im/2', 'autorouting', 'on');
add_line(dut, 'r2_im_s16/1', 'Mux_r24_im/3', 'autorouting', 'on');

% ---- Stage 1 (Cycles 0->2): 96-DSP 3-Tap Time-Varying Zak Rake Combiner ----
build_3tap_complex24_96dsp_subsystem([dut '/Zak_3Tap_Rake_96DSP'], [210, 110, 360, 250]);
add_line(dut, 'w_rake_re_s16/1', 'Zak_3Tap_Rake_96DSP/1', 'autorouting', 'on');
add_line(dut, 'w_rake_im_s16/1', 'Zak_3Tap_Rake_96DSP/2', 'autorouting', 'on');
add_line(dut, 'Mux_r24_re/1',    'Zak_3Tap_Rake_96DSP/3', 'autorouting', 'on');
add_line(dut, 'Mux_r24_im/1',    'Zak_3Tap_Rake_96DSP/4', 'autorouting', 'on');

% ---- Stage 2 (Cycles 2->6): Unitary 8-Point Cooley-Tukey Zak-Doppler FFT (`SFFT_8PT`) ----
build_sfft_8pt_unitary_subsystem([dut '/SFFT_8PT_Unitary'], [415, 115, 565, 245]);
add_line(dut, 'Zak_3Tap_Rake_96DSP/1', 'SFFT_8PT_Unitary/1', 'autorouting', 'on');
add_line(dut, 'Zak_3Tap_Rake_96DSP/2', 'SFFT_8PT_Unitary/2', 'autorouting', 'on');

% ---- Stage 3 (Cycles 6->9): 16-DSP Layer-1 Unfolded Scale & Soft-Box (`x1` @ t+9, `u1` @ t+9) ----
build_l1_init_16dsp_subsystem([dut '/L1_Init_SoftBox_16DSP'], [620, 110, 775, 270]);
add_line(dut, 'SFFT_8PT_Unitary/1', 'L1_Init_SoftBox_16DSP/1', 'autorouting', 'on');
add_line(dut, 'SFFT_8PT_Unitary/2', 'L1_Init_SoftBox_16DSP/2', 'autorouting', 'on');
add_line(dut, 'p_a1/1',             'L1_Init_SoftBox_16DSP/3', 'autorouting', 'on');
add_line(dut, 'p_t1/1',             'L1_Init_SoftBox_16DSP/4', 'autorouting', 'on');

% ---- Stage 4 (Cycles 9->11): 96-DSP 3-Tap Cyclic Fractional-Doppler Interference Engine ----
build_cyclic_doppler_prep_subsystem([dut '/Cyclic_Shift_Prep'], [825, 110, 955, 270]);
add_line(dut, 'L1_Init_SoftBox_16DSP/1', 'Cyclic_Shift_Prep/1', 'autorouting', 'on');
add_line(dut, 'L1_Init_SoftBox_16DSP/2', 'Cyclic_Shift_Prep/2', 'autorouting', 'on');
add_line(dut, 'g_cyc_re_s16/1',          'Cyclic_Shift_Prep/3', 'autorouting', 'on');
add_line(dut, 'g_cyc_im_s16/1',          'Cyclic_Shift_Prep/4', 'autorouting', 'on');

build_3tap_complex24_96dsp_subsystem([dut '/L2_CyclicDoppler_96DSP'], [995, 110, 1145, 270]);
add_line(dut, 'Cyclic_Shift_Prep/1', 'L2_CyclicDoppler_96DSP/1', 'autorouting', 'on');
add_line(dut, 'Cyclic_Shift_Prep/2', 'L2_CyclicDoppler_96DSP/2', 'autorouting', 'on');
add_line(dut, 'Cyclic_Shift_Prep/3', 'L2_CyclicDoppler_96DSP/3', 'autorouting', 'on');
add_line(dut, 'Cyclic_Shift_Prep/4', 'L2_CyclicDoppler_96DSP/4', 'autorouting', 'on');

% ---- Cycle-Exact Alignment Delays to t+11 for Layer-2 Residual & Momentum Update ----
% `yd` leaves SFFT_8PT_Unitary at t+6 -> delay 5 cycles to t+11
add_block('simulink/Discrete/Delay', [dut '/Dly_yd_re_5'], 'DelayLength', '5', 'InitialCondition', '0', 'Position', [995, 310, 1045, 336]);
add_block('simulink/Discrete/Delay', [dut '/Dly_yd_im_5'], 'DelayLength', '5', 'InitialCondition', '0', 'Position', [995, 350, 1045, 376]);
add_line(dut, 'SFFT_8PT_Unitary/1', 'Dly_yd_re_5/1', 'autorouting', 'on');
add_line(dut, 'SFFT_8PT_Unitary/2', 'Dly_yd_im_5/1', 'autorouting', 'on');

% `x1` and `u1` leave L1_Init_SoftBox_16DSP at t+9 -> delay 2 cycles to t+11
add_block('simulink/Discrete/Delay', [dut '/Dly_x1_re_2'], 'DelayLength', '2', 'InitialCondition', '0', 'Position', [995, 395, 1045, 421]);
add_block('simulink/Discrete/Delay', [dut '/Dly_x1_im_2'], 'DelayLength', '2', 'InitialCondition', '0', 'Position', [995, 435, 1045, 461]);
add_block('simulink/Discrete/Delay', [dut '/Dly_u1_re_2'], 'DelayLength', '2', 'InitialCondition', '0', 'Position', [995, 475, 1045, 501]);
add_block('simulink/Discrete/Delay', [dut '/Dly_u1_im_2'], 'DelayLength', '2', 'InitialCondition', '0', 'Position', [995, 515, 1045, 541]);
add_line(dut, 'L1_Init_SoftBox_16DSP/1', 'Dly_x1_re_2/1', 'autorouting', 'on');
add_line(dut, 'L1_Init_SoftBox_16DSP/2', 'Dly_x1_im_2/1', 'autorouting', 'on');
add_line(dut, 'L1_Init_SoftBox_16DSP/3', 'Dly_u1_re_2/1', 'autorouting', 'on');
add_line(dut, 'L1_Init_SoftBox_16DSP/4', 'Dly_u1_im_2/1', 'autorouting', 'on');

% ---- Stage 5 (Cycles 11->15): 32-DSP Layer-2 Residual + Momentum Update & Final Soft-Box ----
build_l2_mom_res_32dsp_subsystem([dut '/L2_MomResUpd_32DSP'], [1210, 150, 1390, 460]);
add_line(dut, 'Dly_yd_re_5/1',            'L2_MomResUpd_32DSP/1',  'autorouting', 'on');
add_line(dut, 'Dly_yd_im_5/1',            'L2_MomResUpd_32DSP/2',  'autorouting', 'on');
add_line(dut, 'L2_CyclicDoppler_96DSP/1', 'L2_MomResUpd_32DSP/3',  'autorouting', 'on');
add_line(dut, 'L2_CyclicDoppler_96DSP/2', 'L2_MomResUpd_32DSP/4',  'autorouting', 'on');
add_line(dut, 'Dly_x1_re_2/1',            'L2_MomResUpd_32DSP/5',  'autorouting', 'on');
add_line(dut, 'Dly_x1_im_2/1',            'L2_MomResUpd_32DSP/6',  'autorouting', 'on');
add_line(dut, 'Dly_u1_re_2/1',            'L2_MomResUpd_32DSP/7',  'autorouting', 'on');
add_line(dut, 'Dly_u1_im_2/1',            'L2_MomResUpd_32DSP/8',  'autorouting', 'on');
add_line(dut, 'p_a2/1',                   'L2_MomResUpd_32DSP/9',  'autorouting', 'on');
add_line(dut, 'p_b2/1',                   'L2_MomResUpd_32DSP/10', 'autorouting', 'on');
add_line(dut, 'p_t2/1',                   'L2_MomResUpd_32DSP/11', 'autorouting', 'on');

% ---- Valid Pipeline Delay (Exact L_PIPE = 15 cycles!) ----
add_block('simulink/Discrete/Delay', [dut '/Dly_Valid_15'], ...
    'DelayLength', '15', 'InitialCondition', 'false', 'Position', [1260, 40, 1330, 68]);
add_line(dut, 'valid_in/1', 'Dly_Valid_15/1', 'autorouting', 'on');

add_block('simulink/Sinks/Out1', [dut '/valid_out'],       'Position', [1450,  45, 1485,  63]);
add_block('simulink/Sinks/Out1', [dut '/x_dd_hat_re_s16'], 'Position', [1450, 220, 1485, 238]);
add_block('simulink/Sinks/Out1', [dut '/x_dd_hat_im_s16'], 'Position', [1450, 340, 1485, 358]);
add_line(dut, 'Dly_Valid_15/1',         'valid_out/1',       'autorouting', 'on');
add_line(dut, 'L2_MomResUpd_32DSP/1',   'x_dd_hat_re_s16/1', 'autorouting', 'on');
add_line(dut, 'L2_MomResUpd_32DSP/2',   'x_dd_hat_im_s16/1', 'autorouting', 'on');

% Top-level wiring & sinks
for k = 1:size(inSpecs, 1)
    add_line(mdl, [inSpecs{k,1} '/1'], sprintf('OTFS_ZAK_240DSP_DUT/%d', k), 'autorouting', 'on');
end

outSinks = {'out_valid', 'out_x_re', 'out_x_im'};
for k = 1:3
    add_block('simulink/Sinks/To Workspace', [mdl '/' outSinks{k}], ...
        'VariableName', outSinks{k}, ...
        'SaveFormat', 'Array', ...
        'Position', [750, 120 + 130*(k-1), 860, 148 + 130*(k-1)]);
    add_line(mdl, sprintf('OTFS_ZAK_240DSP_DUT/%d', k), [outSinks{k} '/1'], 'autorouting', 'on');
end

save_system(mdl, slxPath);
fprintf('[Simulink-OTFS] Saved model: %s\n', slxPath);

%% 3. Export Simulink Architecture Diagrams & Simulate All 4,096 Delay-Doppler Symbols
try
    print(['-s' mdl], '-dpng', '-r200', fullfile(exportDir, 'simulink_otfs_top.png'));
    print(['-s' dut], '-dpng', '-r200', fullfile(exportDir, 'simulink_otfs_dut.png'));
    print(['-s' dut '/SFFT_8PT_Unitary'], '-dpng', '-r200', fullfile(exportDir, 'simulink_sfft_8pt.png'));
catch ME
    fprintf('[Simulink-OTFS] Diagram print warning: %s\n', ME.message);
end

fprintf('[Simulink-OTFS] Running cycle-accurate fixed-point simulation across 512x8 = 4,096 OTFS symbols...\n');
simOut = sim(mdl);

vOut  = logical(simOut.get('out_valid'));
xrOut = int16(simOut.get('out_x_re'));
xiOut = int16(simOut.get('out_x_im'));

validRows = find(vOut);
fprintf('[Simulink-OTFS] Valid output rows captured = %d (expected %d), first valid index = %d (latency = %d cycles)\n', ...
    numel(validRows), M_DELAY, validRows(1), validRows(1) - 1);
assert(numel(validRows) == M_DELAY, 'Valid row count mismatch!');

sim_re = xrOut(validRows, :);
sim_im = xiOut(validRows, :);

diff_re = abs(int32(sim_re) - int32(gold_dd_re));
diff_im = abs(int32(sim_im) - int32(gold_dd_im));
maxDiff = int32(max([diff_re(:); diff_im(:)]));
nMismatches = int32(sum(diff_re(:) > 0) + sum(diff_im(:) > 0));

fprintf('[Simulink-OTFS] Bit-Exact Verification vs. Python Q2.13 Reference: Mismatches = %d / %d (MaxDiff = %d)\n', ...
    nMismatches, M_DELAY * 16, maxDiff);
assert(nMismatches == 0 && maxDiff == 0, 'Simulink vs Python bit-exact check FAILED!');

%% 4. Generate Synthesizable Verilog RTL via Simulink HDL Coder (`makehdl`)
fprintf('[Simulink-OTFS] Generating synthesizable Verilog RTL via Simulink HDL Coder (`makehdl`)...\n');
makehdl(dut, ...
    'TargetLanguage', 'Verilog', ...
    'TargetDirectory', hdlDir, ...
    'ResetType', 'Synchronous', ...
    'ResetAssertedLevel', 'Active-high', ...
    'MinimizeClockEnables', 'off', ...
    'GenerateHDLTestBench', 'off');

rtlMain = fullfile(hdlDir, mdl, 'OTFS_ZAK_240DSP_DUT.v');
assert(exist(rtlMain, 'file') == 2, 'Expected generated Verilog top module missing!');
vFiles = dir(fullfile(hdlDir, mdl, '*.v'));

summaryStruct = struct( ...
    'simulink_model', [mdl '.slx'], ...
    'top_rtl_module', 'OTFS_ZAK_240DSP_DUT', ...
    'generated_verilog_files', numel(vFiles), ...
    'pipeline_latency_cycles', int32(validRows(1) - 1), ...
    'initiation_interval_clocks', int32(1), ...
    'otfs_symbols_per_clock', int32(8), ...
    'total_otfs_symbols_verified', int32(M_DELAY * 8), ...
    'total_int16_words_verified', int32(M_DELAY * 16), ...
    'bit_exact_mismatches_vs_python', int32(nMismatches), ...
    'max_abs_lsb_diff', int32(maxDiff));

fid = fopen(fullfile(exportDir, 'simulink_otfs_summary.json'), 'w');
fwrite(fid, jsonencode(summaryStruct, 'PrettyPrint', true), 'char');
fclose(fid);
close_system(mdl, 0);
fprintf('[Simulink-OTFS] Stage 3 COMPLETE (0 mismatches, %d Verilog modules generated)!\n', numel(vFiles));


%% ========================================================================
%  LOCAL SUBSYSTEM BUILDERS (100% Feed-Forward PREG-Pipelined Systolic)
%  ========================================================================

function add_sat16_chain(sys, tag, srcPort, x0, y0)
    % Clamps wide signed integer to [-32768, 32767] and casts to fixdt(1,16,0)
    satB = [tag '_Clamp'];
    dtcB = [tag '_s16'];
    add_block('simulink/Discontinuities/Saturation', [sys '/' satB], ...
        'UpperLimit', '32767', 'LowerLimit', '-32768', ...
        'Position', [x0, y0, x0+35, y0+26]);
    add_line(sys, srcPort, [satB '/1'], 'autorouting', 'on');
    add_block('simulink/Signal Attributes/Data Type Conversion', [sys '/' dtcB], ...
        'OutDataTypeStr', 'fixdt(1,16,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'on', ...
        'Position', [x0+50, y0, x0+95, y0+26]);
    add_line(sys, [satB '/1'], [dtcB '/1'], 'autorouting', 'on');
end

function build_psi_softbox8_subsystem(subPath, pos)
    % Vectorized [8]-lane leaky soft-box denoiser + 1-cycle output register (1 cycle latency):
    %   u >  t : t + ((u - t) >> 3)
    %   u < -t : -t + ((u + t) >> 3)
    %   else   : u
    add_block('simulink/Ports & Subsystems/Subsystem', subPath, 'Position', pos);
    Simulink.SubSystem.deleteContents(subPath);

    add_block('simulink/Sources/In1', [subPath '/u_8'],   'Position', [20,  40, 55,  58]);
    add_block('simulink/Sources/In1', [subPath '/tau_1'], 'Position', [20, 110, 55, 128]);

    add_block('simulink/Signal Routing/Mux', [subPath '/Mux_t8'], 'Inputs', '8', 'Position', [80, 95, 90, 155]);
    for m = 1:8
        add_line(subPath, 'tau_1/1', sprintf('Mux_t8/%d', m), 'autorouting', 'on');
    end

    add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/u_s20'], ...
        'OutDataTypeStr', 'fixdt(1,20,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', 'Position', [115, 36, 155, 62]);
    add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/t_s20'], ...
        'OutDataTypeStr', 'fixdt(1,20,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', 'Position', [115, 112, 155, 138]);
    add_line(subPath, 'u_8/1',    'u_s20/1', 'autorouting', 'on');
    add_line(subPath, 'Mux_t8/1', 't_s20/1', 'autorouting', 'on');

    add_block('simulink/Math Operations/Gain', [subPath '/Neg_t'], ...
        'Gain', '-1', 'ParamDataTypeStr', 'fixdt(1,8,0)', 'OutDataTypeStr', 'fixdt(1,20,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [180, 175, 215, 201]);
    add_line(subPath, 't_s20/1', 'Neg_t/1', 'autorouting', 'on');

    % Upper branch: t + ((u - t) >> 3)
    add_block('simulink/Math Operations/Sum', [subPath '/Diff_Hi'], ...
        'Inputs', '+-', 'AccumDataTypeStr', 'fixdt(1,20,0)', 'OutDataTypeStr', 'fixdt(1,20,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [215, 35, 245, 70]);
    add_line(subPath, 'u_s20/1', 'Diff_Hi/1', 'autorouting', 'on');
    add_line(subPath, 't_s20/1', 'Diff_Hi/2', 'autorouting', 'on');
    add_block('simulink/Logic and Bit Operations/Shift Arithmetic', [subPath '/Shr3_Hi'], ...
        'BitShiftNumberSource', 'Dialog', 'BitShiftNumber', '3', 'BitShiftDirection', 'Right', ...
        'Position', [265, 35, 305, 70]);
    add_line(subPath, 'Diff_Hi/1', 'Shr3_Hi/1', 'autorouting', 'on');
    add_block('simulink/Math Operations/Sum', [subPath '/Val_Hi'], ...
        'Inputs', '++', 'AccumDataTypeStr', 'fixdt(1,20,0)', 'OutDataTypeStr', 'fixdt(1,20,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [325, 35, 355, 70]);
    add_line(subPath, 't_s20/1',   'Val_Hi/1', 'autorouting', 'on');
    add_line(subPath, 'Shr3_Hi/1', 'Val_Hi/2', 'autorouting', 'on');

    % Lower branch: -t + ((u + t) >> 3)
    add_block('simulink/Math Operations/Sum', [subPath '/Sum_Lo'], ...
        'Inputs', '++', 'AccumDataTypeStr', 'fixdt(1,20,0)', 'OutDataTypeStr', 'fixdt(1,20,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [215, 115, 245, 150]);
    add_line(subPath, 'u_s20/1', 'Sum_Lo/1', 'autorouting', 'on');
    add_line(subPath, 't_s20/1', 'Sum_Lo/2', 'autorouting', 'on');
    add_block('simulink/Logic and Bit Operations/Shift Arithmetic', [subPath '/Shr3_Lo'], ...
        'BitShiftNumberSource', 'Dialog', 'BitShiftNumber', '3', 'BitShiftDirection', 'Right', ...
        'Position', [265, 115, 305, 150]);
    add_line(subPath, 'Sum_Lo/1', 'Shr3_Lo/1', 'autorouting', 'on');
    add_block('simulink/Math Operations/Sum', [subPath '/Val_Lo'], ...
        'Inputs', '++', 'AccumDataTypeStr', 'fixdt(1,20,0)', 'OutDataTypeStr', 'fixdt(1,20,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [325, 125, 355, 160]);
    add_line(subPath, 'Neg_t/1',   'Val_Lo/1', 'autorouting', 'on');
    add_line(subPath, 'Shr3_Lo/1', 'Val_Lo/2', 'autorouting', 'on');

    % Relational comparisons & 2 switches
    add_block('simulink/Logic and Bit Operations/Relational Operator', [subPath '/Cmp_Hi'], ...
        'Operator', '>', 'OutDataTypeStr', 'boolean', 'Position', [380, 75, 410, 100]);
    add_line(subPath, 'u_s20/1', 'Cmp_Hi/1', 'autorouting', 'on');
    add_line(subPath, 't_s20/1', 'Cmp_Hi/2', 'autorouting', 'on');

    add_block('simulink/Logic and Bit Operations/Relational Operator', [subPath '/Cmp_Lo'], ...
        'Operator', '<', 'OutDataTypeStr', 'boolean', 'Position', [380, 175, 410, 200]);
    add_line(subPath, 'u_s20/1', 'Cmp_Lo/1', 'autorouting', 'on');
    add_line(subPath, 'Neg_t/1', 'Cmp_Lo/2', 'autorouting', 'on');

    add_block('simulink/Signal Routing/Switch', [subPath '/Sw_Lo'], ...
        'Criteria', 'u2 ~= 0', 'Position', [440, 145, 475, 205]);
    add_line(subPath, 'Val_Lo/1', 'Sw_Lo/1', 'autorouting', 'on');
    add_line(subPath, 'Cmp_Lo/1', 'Sw_Lo/2', 'autorouting', 'on');
    add_line(subPath, 'u_s20/1',  'Sw_Lo/3', 'autorouting', 'on');

    add_block('simulink/Signal Routing/Switch', [subPath '/Sw_Hi'], ...
        'Criteria', 'u2 ~= 0', 'Position', [505, 55, 540, 115]);
    add_line(subPath, 'Val_Hi/1', 'Sw_Hi/1', 'autorouting', 'on');
    add_line(subPath, 'Cmp_Hi/1', 'Sw_Hi/2', 'autorouting', 'on');
    add_line(subPath, 'Sw_Lo/1',  'Sw_Hi/3', 'autorouting', 'on');

    add_sat16_chain(subPath, 'OutPsi', 'Sw_Hi/1', 560, 72);
    add_block('simulink/Discrete/Delay', [subPath '/Psi_Reg'], ...
        'DelayLength', '1', 'InitialCondition', '0', 'Position', [670, 72, 695, 98]);
    add_line(subPath, 'OutPsi_s16/1', 'Psi_Reg/1', 'autorouting', 'on');

    add_block('simulink/Sinks/Out1', [subPath '/psi_8'], 'Position', [720, 76, 755, 94]);
    add_line(subPath, 'Psi_Reg/1', 'psi_8/1', 'autorouting', 'on');
end

function build_3tap_complex24_96dsp_subsystem(subPath, pos)
    % 96-DSP48E2 3-Tap Complex Vector Dot-Product Engine (Latency = 2 cycles):
    %   Inputs : a_re_24, a_im_24, b_re_24, b_im_24 (each [24] = 3 taps x 8 lanes)
    %   Outputs: y_re_8, y_im_8 = sat16((sum_{tap=0..2} a_tap * b_tap) >> 13)
    add_block('simulink/Ports & Subsystems/Subsystem', subPath, 'Position', pos);
    Simulink.SubSystem.deleteContents(subPath);

    inNames = {'ar_24', 'ai_24', 'br_24', 'bi_24'};
    for k = 1:4
        add_block('simulink/Sources/In1', [subPath '/' inNames{k}], ...
            'Position', [25, 35 + 65*(k-1), 60, 53 + 65*(k-1)]);
    end

    mulSpecs = {
        'Mul24_rr', 'ar_24/1', 'br_24/1', [115,  25, 160,  61];
        'Mul24_ii', 'ai_24/1', 'bi_24/1', [115,  90, 160, 126];
        'Mul24_ri', 'ar_24/1', 'bi_24/1', [115, 160, 160, 196];
        'Mul24_ir', 'ai_24/1', 'br_24/1', [115, 225, 160, 261];
    };
    for k = 1:4
        mName = mulSpecs{k,1};
        pReg  = [mName '_PREG'];
        dName = [mName '_s36'];
        add_block('simulink/Math Operations/Product', [subPath '/' mName], ...
            'Inputs', '**', 'OutDataTypeStr', 'fixdt(1,32,0)', ...
            'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', 'Position', mulSpecs{k,4});
        add_line(subPath, mulSpecs{k,2}, [mName '/1'], 'autorouting', 'on');
        add_line(subPath, mulSpecs{k,3}, [mName '/2'], 'autorouting', 'on');

        add_block('simulink/Discrete/Delay', [subPath '/' pReg], ...
            'DelayLength', '1', 'InitialCondition', '0', ...
            'Position', [175, mulSpecs{k,4}(2)+5, 200, mulSpecs{k,4}(4)-5]);
        add_line(subPath, [mName '/1'], [pReg '/1'], 'autorouting', 'on');

        add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/' dName], ...
            'OutDataTypeStr', 'fixdt(1,36,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', ...
            'Position', [215, mulSpecs{k,4}(2)+5, 255, mulSpecs{k,4}(4)-5]);
        add_line(subPath, [pReg '/1'], [dName '/1'], 'autorouting', 'on');
    end

    add_block('simulink/Math Operations/Sum', [subPath '/CRe_24'], ...
        'Inputs', '+-', 'AccumDataTypeStr', 'fixdt(1,36,0)', 'OutDataTypeStr', 'fixdt(1,36,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [280, 50, 310, 95]);
    add_line(subPath, 'Mul24_rr_s36/1', 'CRe_24/1', 'autorouting', 'on');
    add_line(subPath, 'Mul24_ii_s36/1', 'CRe_24/2', 'autorouting', 'on');

    add_block('simulink/Math Operations/Sum', [subPath '/CIm_24'], ...
        'Inputs', '++', 'AccumDataTypeStr', 'fixdt(1,36,0)', 'OutDataTypeStr', 'fixdt(1,36,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [280, 185, 310, 230]);
    add_line(subPath, 'Mul24_ri_s36/1', 'CIm_24/1', 'autorouting', 'on');
    add_line(subPath, 'Mul24_ir_s36/1', 'CIm_24/2', 'autorouting', 'on');

    add_block('simulink/Math Operations/Sum', [subPath '/TapSum_Re8'], ...
        'Inputs', '+++', 'AccumDataTypeStr', 'fixdt(1,36,0)', 'OutDataTypeStr', 'fixdt(1,36,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [430, 45, 465, 105]);
    add_block('simulink/Math Operations/Sum', [subPath '/TapSum_Im8'], ...
        'Inputs', '+++', 'AccumDataTypeStr', 'fixdt(1,36,0)', 'OutDataTypeStr', 'fixdt(1,36,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [430, 180, 465, 240]);

    tapRanges = {'1:8', '9:16', '17:24'};
    for t = 1:3
        sr = sprintf('SelR_t%d', t);
        si = sprintf('SelI_t%d', t);
        add_block('simulink/Signal Routing/Selector', [subPath '/' sr], ...
            'InputPortWidth', '24', 'IndexOptions', 'Index vector (dialog)', 'Indices', tapRanges{t}, ...
            'Position', [345, 20 + 32*(t-1), 395, 42 + 32*(t-1)]);
        add_block('simulink/Signal Routing/Selector', [subPath '/' si], ...
            'InputPortWidth', '24', 'IndexOptions', 'Index vector (dialog)', 'Indices', tapRanges{t}, ...
            'Position', [345, 155 + 32*(t-1), 395, 177 + 32*(t-1)]);
        add_line(subPath, 'CRe_24/1', [sr '/1'], 'autorouting', 'on');
        add_line(subPath, 'CIm_24/1', [si '/1'], 'autorouting', 'on');
        add_line(subPath, [sr '/1'], sprintf('TapSum_Re8/%d', t), 'autorouting', 'on');
        add_line(subPath, [si '/1'], sprintf('TapSum_Im8/%d', t), 'autorouting', 'on');
    end

    add_block('simulink/Logic and Bit Operations/Shift Arithmetic', [subPath '/Shr13_Re'], ...
        'BitShiftNumberSource', 'Dialog', 'BitShiftNumber', '13', 'BitShiftDirection', 'Right', ...
        'Position', [490, 60, 535, 90]);
    add_block('simulink/Logic and Bit Operations/Shift Arithmetic', [subPath '/Shr13_Im'], ...
        'BitShiftNumberSource', 'Dialog', 'BitShiftNumber', '13', 'BitShiftDirection', 'Right', ...
        'Position', [490, 195, 535, 225]);
    add_line(subPath, 'TapSum_Re8/1', 'Shr13_Re/1', 'autorouting', 'on');
    add_line(subPath, 'TapSum_Im8/1', 'Shr13_Im/1', 'autorouting', 'on');

    add_sat16_chain(subPath, 'YRe', 'Shr13_Re/1', 555, 62);
    add_sat16_chain(subPath, 'YIm', 'Shr13_Im/1', 555, 197);

    add_block('simulink/Discrete/Delay', [subPath '/OutReg_Re'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [665, 62, 690, 88]);
    add_block('simulink/Discrete/Delay', [subPath '/OutReg_Im'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [665, 197, 690, 223]);
    add_line(subPath, 'YRe_s16/1', 'OutReg_Re/1', 'autorouting', 'on');
    add_line(subPath, 'YIm_s16/1', 'OutReg_Im/1', 'autorouting', 'on');

    add_block('simulink/Sinks/Out1', [subPath '/yr_8'], 'Position', [715, 66, 750, 84]);
    add_block('simulink/Sinks/Out1', [subPath '/yi_8'], 'Position', [715, 201, 750, 219]);
    add_line(subPath, 'OutReg_Re/1', 'yr_8/1', 'autorouting', 'on');
    add_line(subPath, 'OutReg_Im/1', 'yi_8/1', 'autorouting', 'on');
end

function build_sfft_8pt_unitary_subsystem(subPath, pos)
    % 3-Stage Pipelined Cooley-Tukey 8-Point Unitary Zak-Doppler FFT (Latency = 4 cycles!)
    % Matches `sfft_8pt_unitary_q13()` in Python bit-for-bit!
    add_block('simulink/Ports & Subsystems/Subsystem', subPath, 'Position', pos);
    Simulink.SubSystem.deleteContents(subPath);

    add_block('simulink/Sources/In1', [subPath '/zr_8'], 'Position', [20,  60, 55,  78]);
    add_block('simulink/Sources/In1', [subPath '/zi_8'], 'Position', [20, 210, 55, 228]);

    % Cast to sfix20 & apply bit-reversed permutation [1 5 3 7 2 6 4 8]
    add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/zr_s20'], ...
        'OutDataTypeStr', 'fixdt(1,20,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', 'Position', [75, 56, 115, 82]);
    add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/zi_s20'], ...
        'OutDataTypeStr', 'fixdt(1,20,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', 'Position', [75, 206, 115, 232]);
    add_line(subPath, 'zr_8/1', 'zr_s20/1', 'autorouting', 'on');
    add_line(subPath, 'zi_8/1', 'zi_s20/1', 'autorouting', 'on');

    % ---- Stage 1 (Stride 1): Even = [1 3 5 7] of bitrev = [1 3 2 4] of zr! Odd = [5 7 6 8] of zr! ----
    add_block('simulink/Signal Routing/Selector', [subPath '/S1_ER'], 'InputPortWidth', '8', 'Indices', '[1 3 2 4]', 'Position', [135, 35, 175, 57]);
    add_block('simulink/Signal Routing/Selector', [subPath '/S1_OR'], 'InputPortWidth', '8', 'Indices', '[5 7 6 8]', 'Position', [135, 75, 175, 97]);
    add_block('simulink/Signal Routing/Selector', [subPath '/S1_EI'], 'InputPortWidth', '8', 'Indices', '[1 3 2 4]', 'Position', [135, 185, 175, 207]);
    add_block('simulink/Signal Routing/Selector', [subPath '/S1_OI'], 'InputPortWidth', '8', 'Indices', '[5 7 6 8]', 'Position', [135, 225, 175, 247]);
    add_line(subPath, 'zr_s20/1', 'S1_ER/1', 'autorouting', 'on');
    add_line(subPath, 'zr_s20/1', 'S1_OR/1', 'autorouting', 'on');
    add_line(subPath, 'zi_s20/1', 'S1_EI/1', 'autorouting', 'on');
    add_line(subPath, 'zi_s20/1', 'S1_OI/1', 'autorouting', 'on');

    add_block('simulink/Math Operations/Sum', [subPath '/S1_AddR'], 'Inputs', '++', 'AccumDataTypeStr', 'fixdt(1,20,0)', 'OutDataTypeStr', 'fixdt(1,20,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [195, 30, 220, 58]);
    add_block('simulink/Math Operations/Sum', [subPath '/S1_SubR'], 'Inputs', '+-', 'AccumDataTypeStr', 'fixdt(1,20,0)', 'OutDataTypeStr', 'fixdt(1,20,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [195, 70, 220, 98]);
    add_block('simulink/Math Operations/Sum', [subPath '/S1_AddI'], 'Inputs', '++', 'AccumDataTypeStr', 'fixdt(1,20,0)', 'OutDataTypeStr', 'fixdt(1,20,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [195, 180, 220, 208]);
    add_block('simulink/Math Operations/Sum', [subPath '/S1_SubI'], 'Inputs', '+-', 'AccumDataTypeStr', 'fixdt(1,20,0)', 'OutDataTypeStr', 'fixdt(1,20,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [195, 220, 220, 248]);
    add_line(subPath, 'S1_ER/1', 'S1_AddR/1', 'autorouting', 'on'); add_line(subPath, 'S1_OR/1', 'S1_AddR/2', 'autorouting', 'on');
    add_line(subPath, 'S1_ER/1', 'S1_SubR/1', 'autorouting', 'on'); add_line(subPath, 'S1_OR/1', 'S1_SubR/2', 'autorouting', 'on');
    add_line(subPath, 'S1_EI/1', 'S1_AddI/1', 'autorouting', 'on'); add_line(subPath, 'S1_OI/1', 'S1_AddI/2', 'autorouting', 'on');
    add_line(subPath, 'S1_EI/1', 'S1_SubI/1', 'autorouting', 'on'); add_line(subPath, 'S1_OI/1', 'S1_SubI/2', 'autorouting', 'on');

    % Interleave [Add(1), Sub(1), Add(2), Sub(2), Add(3), Sub(3), Add(4), Sub(4)] via Mux([Add; Sub]) -> Selector([1 5 2 6 3 7 4 8])!
    add_block('simulink/Signal Routing/Mux', [subPath '/S1_MuxR'], 'Inputs', '2', 'Position', [235, 45, 245, 85]);
    add_block('simulink/Signal Routing/Mux', [subPath '/S1_MuxI'], 'Inputs', '2', 'Position', [235, 195, 245, 235]);
    add_line(subPath, 'S1_AddR/1', 'S1_MuxR/1', 'autorouting', 'on'); add_line(subPath, 'S1_SubR/1', 'S1_MuxR/2', 'autorouting', 'on');
    add_line(subPath, 'S1_AddI/1', 'S1_MuxI/1', 'autorouting', 'on'); add_line(subPath, 'S1_SubI/1', 'S1_MuxI/2', 'autorouting', 'on');

    add_block('simulink/Signal Routing/Selector', [subPath '/S1_IntR'], 'InputPortWidth', '8', 'Indices', '[1 5 2 6 3 7 4 8]', 'Position', [260, 52, 295, 78]);
    add_block('simulink/Signal Routing/Selector', [subPath '/S1_IntI'], 'InputPortWidth', '8', 'Indices', '[1 5 2 6 3 7 4 8]', 'Position', [260, 202, 295, 228]);
    add_line(subPath, 'S1_MuxR/1', 'S1_IntR/1', 'autorouting', 'on');
    add_line(subPath, 'S1_MuxI/1', 'S1_IntI/1', 'autorouting', 'on');

    add_block('simulink/Discrete/Delay', [subPath '/Reg_U1R'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [310, 52, 332, 78]);
    add_block('simulink/Discrete/Delay', [subPath '/Reg_U1I'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [310, 202, 332, 228]);
    add_line(subPath, 'S1_IntR/1', 'Reg_U1R/1', 'autorouting', 'on');
    add_line(subPath, 'S1_IntI/1', 'Reg_U1I/1', 'autorouting', 'on');

    % ---- Stage 2 (Stride 2, W8^0=1, W8^2=-j): ----
    % Even u1 indices = [1 2 5 6]; Odd u1 indices = [3 4 7 8] where indices 4 and 8 multiply by -j: (xr + j*xi)*(-j) = +xi - j*xr!
    add_block('simulink/Signal Routing/Selector', [subPath '/S2_ER'], 'InputPortWidth', '8', 'Indices', '[1 2 5 6]', 'Position', [350, 30, 385, 52]);
    add_block('simulink/Signal Routing/Selector', [subPath '/S2_EI'], 'InputPortWidth', '8', 'Indices', '[1 2 5 6]', 'Position', [350, 180, 385, 202]);
    add_line(subPath, 'Reg_U1R/1', 'S2_ER/1', 'autorouting', 'on');
    add_line(subPath, 'Reg_U1I/1', 'S2_EI/1', 'autorouting', 'on');

    % Build twisted odd vector t2_re = [u1_r(3), u1_i(4), u1_r(7), u1_i(8)] and t2_im = [u1_i(3), -u1_r(4), u1_i(7), -u1_r(8)]
    add_block('simulink/Math Operations/Gain', [subPath '/Neg_U1R'], 'Gain', '-1', 'ParamDataTypeStr', 'fixdt(1,8,0)', 'OutDataTypeStr', 'fixdt(1,20,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [350, 115, 380, 137]);
    add_line(subPath, 'Reg_U1R/1', 'Neg_U1R/1', 'autorouting', 'on');

    % Mux16_R = [u1_r(1:8); u1_i(1:8)] -> select [3, 8+4, 7, 8+8] = [3 12 7 16]!
    add_block('simulink/Signal Routing/Mux', [subPath '/S2_PoolR'], 'Inputs', '2', 'Position', [395, 70, 403, 105]);
    add_line(subPath, 'Reg_U1R/1', 'S2_PoolR/1', 'autorouting', 'on');
    add_line(subPath, 'Reg_U1I/1', 'S2_PoolR/2', 'autorouting', 'on');
    add_block('simulink/Signal Routing/Selector', [subPath '/S2_TR'], 'InputPortWidth', '16', 'Indices', '[3 12 7 16]', 'Position', [415, 75, 450, 97]);
    add_line(subPath, 'S2_PoolR/1', 'S2_TR/1', 'autorouting', 'on');

    % Mux16_I = [u1_i(1:8); -u1_r(1:8)] -> select [3, 8+4, 7, 8+8] = [3 12 7 16]!
    add_block('simulink/Signal Routing/Mux', [subPath '/S2_PoolI'], 'Inputs', '2', 'Position', [395, 220, 403, 255]);
    add_line(subPath, 'Reg_U1I/1', 'S2_PoolI/1', 'autorouting', 'on');
    add_line(subPath, 'Neg_U1R/1', 'S2_PoolI/2', 'autorouting', 'on');
    add_block('simulink/Signal Routing/Selector', [subPath '/S2_TI'], 'InputPortWidth', '16', 'Indices', '[3 12 7 16]', 'Position', [415, 225, 450, 247]);
    add_line(subPath, 'S2_PoolI/1', 'S2_TI/1', 'autorouting', 'on');

    add_block('simulink/Math Operations/Sum', [subPath '/S2_AddR'], 'Inputs', '++', 'AccumDataTypeStr', 'fixdt(1,20,0)', 'OutDataTypeStr', 'fixdt(1,20,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [465, 30, 490, 58]);
    add_block('simulink/Math Operations/Sum', [subPath '/S2_SubR'], 'Inputs', '+-', 'AccumDataTypeStr', 'fixdt(1,20,0)', 'OutDataTypeStr', 'fixdt(1,20,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [465, 70, 490, 98]);
    add_block('simulink/Math Operations/Sum', [subPath '/S2_AddI'], 'Inputs', '++', 'AccumDataTypeStr', 'fixdt(1,20,0)', 'OutDataTypeStr', 'fixdt(1,20,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [465, 180, 490, 208]);
    add_block('simulink/Math Operations/Sum', [subPath '/S2_SubI'], 'Inputs', '+-', 'AccumDataTypeStr', 'fixdt(1,20,0)', 'OutDataTypeStr', 'fixdt(1,20,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [465, 220, 490, 248]);
    add_line(subPath, 'S2_ER/1', 'S2_AddR/1', 'autorouting', 'on'); add_line(subPath, 'S2_TR/1', 'S2_AddR/2', 'autorouting', 'on');
    add_line(subPath, 'S2_ER/1', 'S2_SubR/1', 'autorouting', 'on'); add_line(subPath, 'S2_TR/1', 'S2_SubR/2', 'autorouting', 'on');
    add_line(subPath, 'S2_EI/1', 'S2_AddI/1', 'autorouting', 'on'); add_line(subPath, 'S2_TI/1', 'S2_AddI/2', 'autorouting', 'on');
    add_line(subPath, 'S2_EI/1', 'S2_SubI/1', 'autorouting', 'on'); add_line(subPath, 'S2_TI/1', 'S2_SubI/2', 'autorouting', 'on');

    % Reassemble u2 = [Add(1:2), Sub(1:2), Add(3:4), Sub(3:4)] -> from [Add(1:4); Sub(1:4)] select [1 2 5 6 3 4 7 8]!
    add_block('simulink/Signal Routing/Mux', [subPath '/S2_MuxR'], 'Inputs', '2', 'Position', [505, 45, 513, 85]);
    add_block('simulink/Signal Routing/Mux', [subPath '/S2_MuxI'], 'Inputs', '2', 'Position', [505, 195, 513, 235]);
    add_line(subPath, 'S2_AddR/1', 'S2_MuxR/1', 'autorouting', 'on'); add_line(subPath, 'S2_SubR/1', 'S2_MuxR/2', 'autorouting', 'on');
    add_line(subPath, 'S2_AddI/1', 'S2_MuxI/1', 'autorouting', 'on'); add_line(subPath, 'S2_SubI/1', 'S2_MuxI/2', 'autorouting', 'on');

    add_block('simulink/Signal Routing/Selector', [subPath '/S2_IntR'], 'InputPortWidth', '8', 'Indices', '[1 2 5 6 3 4 7 8]', 'Position', [525, 52, 560, 78]);
    add_block('simulink/Signal Routing/Selector', [subPath '/S2_IntI'], 'InputPortWidth', '8', 'Indices', '[1 2 5 6 3 4 7 8]', 'Position', [525, 202, 560, 228]);
    add_line(subPath, 'S2_MuxR/1', 'S2_IntR/1', 'autorouting', 'on');
    add_line(subPath, 'S2_MuxI/1', 'S2_IntI/1', 'autorouting', 'on');

    add_block('simulink/Discrete/Delay', [subPath '/Reg_U2R'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [575, 52, 597, 78]);
    add_block('simulink/Discrete/Delay', [subPath '/Reg_U2I'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [575, 202, 597, 228]);
    add_line(subPath, 'S2_IntR/1', 'Reg_U2R/1', 'autorouting', 'on');
    add_line(subPath, 'S2_IntI/1', 'Reg_U2I/1', 'autorouting', 'on');

    % ---- Stage 3 (Stride 4, Unitary 1/sqrt(8) Fused Twiddles): ----
    add_block('simulink/Signal Routing/Selector', [subPath '/S3_ER'], 'InputPortWidth', '8', 'Indices', '1:4', 'Position', [615, 25, 645, 47]);
    add_block('simulink/Signal Routing/Selector', [subPath '/S3_OR'], 'InputPortWidth', '8', 'Indices', '5:8', 'Position', [615, 70, 645, 92]);
    add_block('simulink/Signal Routing/Selector', [subPath '/S3_EI'], 'InputPortWidth', '8', 'Indices', '1:4', 'Position', [615, 175, 645, 197]);
    add_block('simulink/Signal Routing/Selector', [subPath '/S3_OI'], 'InputPortWidth', '8', 'Indices', '5:8', 'Position', [615, 220, 645, 242]);
    add_line(subPath, 'Reg_U2R/1', 'S3_ER/1', 'autorouting', 'on'); add_line(subPath, 'Reg_U2R/1', 'S3_OR/1', 'autorouting', 'on');
    add_line(subPath, 'Reg_U2I/1', 'S3_EI/1', 'autorouting', 'on'); add_line(subPath, 'Reg_U2I/1', 'S3_OI/1', 'autorouting', 'on');

    add_block('simulink/Sources/Constant', [subPath '/C_2896'], 'Value', 'fi([2896 2896 2896 2896], 1, 16, 0)', 'Position', [610, 120, 650, 142]);
    add_block('simulink/Sources/Constant', [subPath '/C_TwR'],  'Value', 'fi([2896 2048 0 -2048], 1, 16, 0)',   'Position', [610, 270, 650, 292]);
    add_block('simulink/Sources/Constant', [subPath '/C_TwI'],  'Value', 'fi([0 -2048 -2896 -2048], 1, 16, 0)', 'Position', [610, 310, 650, 332]);

    s3Muls = {
        'M3_ER',  'C_2896/1', 'S3_ER/1', [675,  20, 710,  46];
        'M3_EI',  'C_2896/1', 'S3_EI/1', [675, 170, 710, 196];
        'M3_Orr', 'C_TwR/1',  'S3_OR/1', [675,  60, 710,  86];
        'M3_Oii', 'C_TwI/1',  'S3_OI/1', [675, 100, 710, 126];
        'M3_Ori', 'C_TwR/1',  'S3_OI/1', [675, 210, 710, 236];
        'M3_Oir', 'C_TwI/1',  'S3_OR/1', [675, 250, 710, 276];
    };
    for k = 1:size(s3Muls, 1)
        mn = s3Muls{k,1};
        pr = [mn '_PREG'];
        add_block('simulink/Math Operations/Product', [subPath '/' mn], ...
            'Inputs', '**', 'OutDataTypeStr', 'fixdt(1,36,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', ...
            'Position', s3Muls{k,4});
        add_line(subPath, s3Muls{k,2}, [mn '/1'], 'autorouting', 'on');
        add_line(subPath, s3Muls{k,3}, [mn '/2'], 'autorouting', 'on');
        add_block('simulink/Discrete/Delay', [subPath '/' pr], 'DelayLength', '1', 'InitialCondition', '0', ...
            'Position', [725, s3Muls{k,4}(2)+2, 747, s3Muls{k,4}(4)-2]);
        add_line(subPath, [mn '/1'], [pr '/1'], 'autorouting', 'on');
    end

    add_block('simulink/Math Operations/Sum', [subPath '/OR_Prod'], 'Inputs', '+-', 'AccumDataTypeStr', 'fixdt(1,36,0)', 'OutDataTypeStr', 'fixdt(1,36,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [765, 68, 790, 102]);
    add_line(subPath, 'M3_Orr_PREG/1', 'OR_Prod/1', 'autorouting', 'on');
    add_line(subPath, 'M3_Oii_PREG/1', 'OR_Prod/2', 'autorouting', 'on');

    add_block('simulink/Math Operations/Sum', [subPath '/OI_Prod'], 'Inputs', '++', 'AccumDataTypeStr', 'fixdt(1,36,0)', 'OutDataTypeStr', 'fixdt(1,36,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [765, 218, 790, 252]);
    add_line(subPath, 'M3_Ori_PREG/1', 'OI_Prod/1', 'autorouting', 'on');
    add_line(subPath, 'M3_Oir_PREG/1', 'OI_Prod/2', 'autorouting', 'on');

    add_block('simulink/Math Operations/Sum', [subPath '/Y_TopR'], 'Inputs', '++', 'AccumDataTypeStr', 'fixdt(1,36,0)', 'OutDataTypeStr', 'fixdt(1,36,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [810, 25, 835, 55]);
    add_block('simulink/Math Operations/Sum', [subPath '/Y_BotR'], 'Inputs', '+-', 'AccumDataTypeStr', 'fixdt(1,36,0)', 'OutDataTypeStr', 'fixdt(1,36,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [810, 68, 835, 98]);
    add_block('simulink/Math Operations/Sum', [subPath '/Y_TopI'], 'Inputs', '++', 'AccumDataTypeStr', 'fixdt(1,36,0)', 'OutDataTypeStr', 'fixdt(1,36,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [810, 175, 835, 205]);
    add_block('simulink/Math Operations/Sum', [subPath '/Y_BotI'], 'Inputs', '+-', 'AccumDataTypeStr', 'fixdt(1,36,0)', 'OutDataTypeStr', 'fixdt(1,36,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [810, 218, 835, 248]);
    add_line(subPath, 'M3_ER_PREG/1', 'Y_TopR/1', 'autorouting', 'on'); add_line(subPath, 'OR_Prod/1', 'Y_TopR/2', 'autorouting', 'on');
    add_line(subPath, 'M3_ER_PREG/1', 'Y_BotR/1', 'autorouting', 'on'); add_line(subPath, 'OR_Prod/1', 'Y_BotR/2', 'autorouting', 'on');
    add_line(subPath, 'M3_EI_PREG/1', 'Y_TopI/1', 'autorouting', 'on'); add_line(subPath, 'OI_Prod/1', 'Y_TopI/2', 'autorouting', 'on');
    add_line(subPath, 'M3_EI_PREG/1', 'Y_BotI/1', 'autorouting', 'on'); add_line(subPath, 'OI_Prod/1', 'Y_BotI/2', 'autorouting', 'on');

    add_block('simulink/Signal Routing/Mux', [subPath '/S3_MuxR'], 'Inputs', '2', 'Position', [855, 42, 863, 82]);
    add_block('simulink/Signal Routing/Mux', [subPath '/S3_MuxI'], 'Inputs', '2', 'Position', [855, 192, 863, 232]);
    add_line(subPath, 'Y_TopR/1', 'S3_MuxR/1', 'autorouting', 'on'); add_line(subPath, 'Y_BotR/1', 'S3_MuxR/2', 'autorouting', 'on');
    add_line(subPath, 'Y_TopI/1', 'S3_MuxI/1', 'autorouting', 'on'); add_line(subPath, 'Y_BotI/1', 'S3_MuxI/2', 'autorouting', 'on');

    add_block('simulink/Logic and Bit Operations/Shift Arithmetic', [subPath '/S3_ShrR'], 'BitShiftNumberSource', 'Dialog', 'BitShiftNumber', '13', 'BitShiftDirection', 'Right', 'Position', [880, 48, 920, 76]);
    add_block('simulink/Logic and Bit Operations/Shift Arithmetic', [subPath '/S3_ShrI'], 'BitShiftNumberSource', 'Dialog', 'BitShiftNumber', '13', 'BitShiftDirection', 'Right', 'Position', [880, 198, 920, 226]);
    add_line(subPath, 'S3_MuxR/1', 'S3_ShrR/1', 'autorouting', 'on');
    add_line(subPath, 'S3_MuxI/1', 'S3_ShrI/1', 'autorouting', 'on');

    add_sat16_chain(subPath, 'YDD_R', 'S3_ShrR/1', 935, 49);
    add_sat16_chain(subPath, 'YDD_I', 'S3_ShrI/1', 935, 199);

    add_block('simulink/Discrete/Delay', [subPath '/Reg_OutR'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [1045, 49, 1068, 75]);
    add_block('simulink/Discrete/Delay', [subPath '/Reg_OutI'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [1045, 199, 1068, 225]);
    add_line(subPath, 'YDD_R_s16/1', 'Reg_OutR/1', 'autorouting', 'on');
    add_line(subPath, 'YDD_I_s16/1', 'Reg_OutI/1', 'autorouting', 'on');

    add_block('simulink/Sinks/Out1', [subPath '/ydd_r_8'], 'Position', [1090, 53, 1125, 71]);
    add_block('simulink/Sinks/Out1', [subPath '/ydd_i_8'], 'Position', [1090, 203, 1125, 221]);
    add_line(subPath, 'Reg_OutR/1', 'ydd_r_8/1', 'autorouting', 'on');
    add_line(subPath, 'Reg_OutI/1', 'ydd_i_8/1', 'autorouting', 'on');
end

function add_scalar_vec8_mul_q13(sys, tag, scalarPort, vec8Port, x0, y0)
    % 8 DSP48E2s + 1-cycle PREG + >> 13
    muxB  = [tag '_Mux8'];
    prodB = [tag '_Mul8DSP'];
    pregB = [tag '_PREG'];
    shrB  = [tag '_Shr13'];
    add_block('simulink/Signal Routing/Mux', [sys '/' muxB], 'Inputs', '8', 'Position', [x0, y0, x0+10, y0+56]);
    for m = 1:8
        add_line(sys, scalarPort, sprintf('%s/%d', muxB, m), 'autorouting', 'on');
    end
    add_block('simulink/Math Operations/Product', [sys '/' prodB], ...
        'Inputs', '**', 'OutDataTypeStr', 'fixdt(1,32,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', ...
        'Position', [x0+28, y0+10, x0+65, y0+44]);
    add_line(sys, [muxB '/1'], [prodB '/1'], 'autorouting', 'on');
    add_line(sys, vec8Port,    [prodB '/2'], 'autorouting', 'on');
    add_block('simulink/Discrete/Delay', [sys '/' pregB], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [x0+80, y0+14, x0+104, y0+40]);
    add_line(sys, [prodB '/1'], [pregB '/1'], 'autorouting', 'on');
    add_block('simulink/Logic and Bit Operations/Shift Arithmetic', [sys '/' shrB], ...
        'BitShiftNumberSource', 'Dialog', 'BitShiftNumber', '13', 'BitShiftDirection', 'Right', ...
        'Position', [x0+118, y0+10, x0+160, y0+44]);
    add_line(sys, [pregB '/1'], [shrB '/1'], 'autorouting', 'on');
end

function build_l1_init_16dsp_subsystem(subPath, pos)
    % 16 DSP48E2s, Latency = 3 cycles (outputs x1_re, x1_im, u1_re_dly, u1_im_dly all @ +3 cycles!)
    add_block('simulink/Ports & Subsystems/Subsystem', subPath, 'Position', pos);
    Simulink.SubSystem.deleteContents(subPath);

    inNames = {'yd_r8', 'yd_i8', 'a1_s16', 't1_s16'};
    for k = 1:4
        add_block('simulink/Sources/In1', [subPath '/' inNames{k}], 'Position', [25, 35 + 65*(k-1), 60, 53 + 65*(k-1)]);
    end

    add_scalar_vec8_mul_q13(subPath, 'A1R', 'a1_s16/1', 'yd_r8/1', 95, 30);
    add_scalar_vec8_mul_q13(subPath, 'A1I', 'a1_s16/1', 'yd_i8/1', 95, 120);
    add_sat16_chain(subPath, 'U1R', 'A1R_Shr13/1', 275, 36);
    add_sat16_chain(subPath, 'U1I', 'A1I_Shr13/1', 275, 126);

    add_block('simulink/Discrete/Delay', [subPath '/U1R_Reg'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [385, 36, 408, 62]);
    add_block('simulink/Discrete/Delay', [subPath '/U1I_Reg'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [385, 126, 408, 152]);
    add_line(subPath, 'U1R_s16/1', 'U1R_Reg/1', 'autorouting', 'on');
    add_line(subPath, 'U1I_s16/1', 'U1I_Reg/1', 'autorouting', 'on');

    build_psi_softbox8_subsystem([subPath '/Psi1_Re'], [430,  25, 520,  75]);
    build_psi_softbox8_subsystem([subPath '/Psi1_Im'], [430, 115, 520, 165]);
    add_line(subPath, 'U1R_Reg/1', 'Psi1_Re/1', 'autorouting', 'on');
    add_line(subPath, 't1_s16/1',  'Psi1_Re/2', 'autorouting', 'on');
    add_line(subPath, 'U1I_Reg/1', 'Psi1_Im/1', 'autorouting', 'on');
    add_line(subPath, 't1_s16/1',  'Psi1_Im/2', 'autorouting', 'on');

    % Delay u1 by 1 extra cycle to match Psi1's 1-cycle output register (both @ +3 cycles)
    add_block('simulink/Discrete/Delay', [subPath '/U1R_Dly'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [460, 195, 490, 221]);
    add_block('simulink/Discrete/Delay', [subPath '/U1I_Dly'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [460, 240, 490, 266]);
    add_line(subPath, 'U1R_Reg/1', 'U1R_Dly/1', 'autorouting', 'on');
    add_line(subPath, 'U1I_Reg/1', 'U1I_Dly/1', 'autorouting', 'on');

    add_block('simulink/Sinks/Out1', [subPath '/x1_r8'], 'Position', [550,  42, 585,  60]);
    add_block('simulink/Sinks/Out1', [subPath '/x1_i8'], 'Position', [550, 132, 585, 150]);
    add_block('simulink/Sinks/Out1', [subPath '/u1_r8'], 'Position', [550, 200, 585, 218]);
    add_block('simulink/Sinks/Out1', [subPath '/u1_i8'], 'Position', [550, 245, 585, 263]);
    add_line(subPath, 'Psi1_Re/1', 'x1_r8/1', 'autorouting', 'on');
    add_line(subPath, 'Psi1_Im/1', 'x1_i8/1', 'autorouting', 'on');
    add_line(subPath, 'U1R_Dly/1', 'u1_r8/1', 'autorouting', 'on');
    add_line(subPath, 'U1I_Dly/1', 'u1_i8/1', 'autorouting', 'on');
end

function build_cyclic_doppler_prep_subsystem(subPath, pos)
    % Zero-cycle wire router preparing [24]-wide cyclic Doppler operands for 96-DSP engine:
    %   g_rep24 = [rep8(g_1); rep8(g_2); rep8(g_3)]
    %   x_cyc24 = [x([8 1:7]); x(1:8); x([2:8 1])]
    add_block('simulink/Ports & Subsystems/Subsystem', subPath, 'Position', pos);
    Simulink.SubSystem.deleteContents(subPath);

    inNames = {'xr_8', 'xi_8', 'gr_3', 'gi_3'};
    for k = 1:4
        add_block('simulink/Sources/In1', [subPath '/' inNames{k}], 'Position', [25, 35 + 65*(k-1), 60, 53 + 65*(k-1)]);
    end

    repIdx = '[1 1 1 1 1 1 1 1 2 2 2 2 2 2 2 2 3 3 3 3 3 3 3 3]';
    cycIdx = '[8 1 2 3 4 5 6 7 1 2 3 4 5 6 7 8 2 3 4 5 6 7 8 1]';

    add_block('simulink/Signal Routing/Selector', [subPath '/Rep_GR24'], 'InputPortWidth', '3', 'Indices', repIdx, 'Position', [115, 160, 175, 188]);
    add_block('simulink/Signal Routing/Selector', [subPath '/Rep_GI24'], 'InputPortWidth', '3', 'Indices', repIdx, 'Position', [115, 225, 175, 253]);
    add_block('simulink/Signal Routing/Selector', [subPath '/Cyc_XR24'], 'InputPortWidth', '8', 'Indices', cycIdx, 'Position', [115,  30, 175,  58]);
    add_block('simulink/Signal Routing/Selector', [subPath '/Cyc_XI24'], 'InputPortWidth', '8', 'Indices', cycIdx, 'Position', [115,  95, 175, 123]);

    add_line(subPath, 'gr_3/1', 'Rep_GR24/1', 'autorouting', 'on');
    add_line(subPath, 'gi_3/1', 'Rep_GI24/1', 'autorouting', 'on');
    add_line(subPath, 'xr_8/1', 'Cyc_XR24/1', 'autorouting', 'on');
    add_line(subPath, 'xi_8/1', 'Cyc_XI24/1', 'autorouting', 'on');

    add_block('simulink/Sinks/Out1', [subPath '/gr_24'], 'Position', [220, 165, 255, 183]);
    add_block('simulink/Sinks/Out1', [subPath '/gi_24'], 'Position', [220, 230, 255, 248]);
    add_block('simulink/Sinks/Out1', [subPath '/xr_24'], 'Position', [220,  35, 255,  53]);
    add_block('simulink/Sinks/Out1', [subPath '/xi_24'], 'Position', [220, 100, 255, 118]);
    add_line(subPath, 'Rep_GR24/1', 'gr_24/1', 'autorouting', 'on');
    add_line(subPath, 'Rep_GI24/1', 'gi_24/1', 'autorouting', 'on');
    add_line(subPath, 'Cyc_XR24/1', 'xr_24/1', 'autorouting', 'on');
    add_line(subPath, 'Cyc_XI24/1', 'xi_24/1', 'autorouting', 'on');
end

function build_l2_mom_res_32dsp_subsystem(subPath, pos)
    % 32 DSP48E2s, Latency = 4 cycles:
    %   +1: e2 = sat16(yd - v2), d2 = sat16(x1 - u1) [registered into DSP AREG/BREG]
    %   +2: PREG after a2*e2 (16 DSPs) and b2*d2 (16 DSPs)
    %   +3: u2 = sat16(x1 + ((a2*e2)>>13) + ((b2*d2)>>13)) [registered]
    %   +4: x2 = Psi_tau2(u2) [registered]
    add_block('simulink/Ports & Subsystems/Subsystem', subPath, 'Position', pos);
    Simulink.SubSystem.deleteContents(subPath);

    inNames = {'yd_r','yd_i','v2_r','v2_i','x1_r','x1_i','u1_r','u1_i','a2_s16','b2_s16','t2_s16'};
    for k = 1:numel(inNames)
        add_block('simulink/Sources/In1', [subPath '/' inNames{k}], 'Position', [20, 25 + 42*(k-1), 55, 43 + 42*(k-1)]);
    end

    % Cast to sfix20 for exact difference before sat16
    sigs8 = {'yd_r','yd_i','v2_r','v2_i','x1_r','x1_i','u1_r','u1_i'};
    for k = 1:numel(sigs8)
        nm = sigs8{k};
        add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/' nm '_20'], ...
            'OutDataTypeStr', 'fixdt(1,20,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', ...
            'Position', [75, 23 + 42*(k-1), 110, 45 + 42*(k-1)]);
        add_line(subPath, [nm '/1'], [nm '_20/1'], 'autorouting', 'on');
    end

    diffPairs = {
        'Sub_e2r', 'yd_r_20/1', 'v2_r_20/1', 'E2R', 30;
        'Sub_e2i', 'yd_i_20/1', 'v2_i_20/1', 'E2I', 95;
        'Sub_d2r', 'x1_r_20/1', 'u1_r_20/1', 'D2R', 165;
        'Sub_d2i', 'x1_i_20/1', 'u1_i_20/1', 'D2I', 230;
    };
    for k = 1:4
        sn  = diffPairs{k,1};
        tg  = diffPairs{k,4};
        yy  = diffPairs{k,5};
        add_block('simulink/Math Operations/Sum', [subPath '/' sn], ...
            'Inputs', '+-', 'AccumDataTypeStr', 'fixdt(1,20,0)', 'OutDataTypeStr', 'fixdt(1,20,0)', ...
            'SaturateOnIntegerOverflow', 'off', 'Position', [135, yy, 160, yy+30]);
        add_line(subPath, diffPairs{k,2}, [sn '/1'], 'autorouting', 'on');
        add_line(subPath, diffPairs{k,3}, [sn '/2'], 'autorouting', 'on');
        add_sat16_chain(subPath, tg, [sn '/1'], 175, yy+2);
        add_block('simulink/Discrete/Delay', [subPath '/' tg '_Reg'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [280, yy+2, 302, yy+28]);
        add_line(subPath, [tg '_s16/1'], [tg '_Reg/1'], 'autorouting', 'on');
    end

    % 4 x 8 = 32 DSP48E2 multipliers (+1 PREG cycle inside helper -> @ +2 cycles)
    add_scalar_vec8_mul_q13(subPath, 'A2ER', 'a2_s16/1', 'E2R_Reg/1', 325, 25);
    add_scalar_vec8_mul_q13(subPath, 'A2EI', 'a2_s16/1', 'E2I_Reg/1', 325, 95);
    add_scalar_vec8_mul_q13(subPath, 'B2DR', 'b2_s16/1', 'D2R_Reg/1', 325, 165);
    add_scalar_vec8_mul_q13(subPath, 'B2DI', 'b2_s16/1', 'D2I_Reg/1', 325, 235);

    % Delay x1_r_20 & x1_i_20 by 2 cycles to align with Shr13 outputs (@ +2 cycles)
    add_block('simulink/Discrete/Delay', [subPath '/X1R_D2'], 'DelayLength', '2', 'InitialCondition', '0', 'Position', [450, 310, 480, 336]);
    add_block('simulink/Discrete/Delay', [subPath '/X1I_D2'], 'DelayLength', '2', 'InitialCondition', '0', 'Position', [450, 355, 480, 381]);
    add_line(subPath, 'x1_r_20/1', 'X1R_D2/1', 'autorouting', 'on');
    add_line(subPath, 'x1_i_20/1', 'X1I_D2/1', 'autorouting', 'on');

    shNames = {'A2ER_Shr13', 'A2EI_Shr13', 'B2DR_Shr13', 'B2DI_Shr13'};
    for k = 1:4
        cn = sprintf('C24_%d', k);
        add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/' cn], ...
            'OutDataTypeStr', 'fixdt(1,24,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', ...
            'Position', [500, 30 + 68*(k-1), 535, 54 + 68*(k-1)]);
        add_line(subPath, [shNames{k} '/1'], [cn '/1'], 'autorouting', 'on');
    end
    add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/X1R_24'], 'OutDataTypeStr', 'fixdt(1,24,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', 'Position', [500, 310, 535, 336]);
    add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/X1I_24'], 'OutDataTypeStr', 'fixdt(1,24,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', 'Position', [500, 355, 535, 381]);
    add_line(subPath, 'X1R_D2/1', 'X1R_24/1', 'autorouting', 'on');
    add_line(subPath, 'X1I_D2/1', 'X1I_24/1', 'autorouting', 'on');

    add_block('simulink/Math Operations/Sum', [subPath '/Add3_R'], 'Inputs', '+++', 'AccumDataTypeStr', 'fixdt(1,24,0)', 'OutDataTypeStr', 'fixdt(1,24,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [560, 45, 590, 95]);
    add_line(subPath, 'X1R_24/1', 'Add3_R/1', 'autorouting', 'on');
    add_line(subPath, 'C24_1/1',  'Add3_R/2', 'autorouting', 'on');
    add_line(subPath, 'C24_3/1',  'Add3_R/3', 'autorouting', 'on');

    add_block('simulink/Math Operations/Sum', [subPath '/Add3_I'], 'Inputs', '+++', 'AccumDataTypeStr', 'fixdt(1,24,0)', 'OutDataTypeStr', 'fixdt(1,24,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [560, 180, 590, 230]);
    add_line(subPath, 'X1I_24/1', 'Add3_I/1', 'autorouting', 'on');
    add_line(subPath, 'C24_2/1',  'Add3_I/2', 'autorouting', 'on');
    add_line(subPath, 'C24_4/1',  'Add3_I/3', 'autorouting', 'on');

    add_sat16_chain(subPath, 'U2R', 'Add3_R/1', 610, 57);
    add_sat16_chain(subPath, 'U2I', 'Add3_I/1', 610, 192);

    add_block('simulink/Discrete/Delay', [subPath '/U2R_Reg'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [720, 57, 742, 83]);
    add_block('simulink/Discrete/Delay', [subPath '/U2I_Reg'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [720, 192, 742, 218]);
    add_line(subPath, 'U2R_s16/1', 'U2R_Reg/1', 'autorouting', 'on');
    add_line(subPath, 'U2I_s16/1', 'U2I_Reg/1', 'autorouting', 'on');

    build_psi_softbox8_subsystem([subPath '/Psi2_Re'], [765,  45, 855,  95]);
    build_psi_softbox8_subsystem([subPath '/Psi2_Im'], [765, 180, 855, 230]);
    add_line(subPath, 'U2R_Reg/1', 'Psi2_Re/1', 'autorouting', 'on');
    add_line(subPath, 't2_s16/1',  'Psi2_Re/2', 'autorouting', 'on');
    add_line(subPath, 'U2I_Reg/1', 'Psi2_Im/1', 'autorouting', 'on');
    add_line(subPath, 't2_s16/1',  'Psi2_Im/2', 'autorouting', 'on');

    add_block('simulink/Sinks/Out1', [subPath '/x2_r8'], 'Position', [885,  62, 920,  80]);
    add_block('simulink/Sinks/Out1', [subPath '/x2_i8'], 'Position', [885, 197, 920, 215]);
    add_line(subPath, 'Psi2_Re/1', 'x2_r8/1', 'autorouting', 'on');
    add_line(subPath, 'Psi2_Im/1', 'x2_i8/1', 'autorouting', 'on');
end
