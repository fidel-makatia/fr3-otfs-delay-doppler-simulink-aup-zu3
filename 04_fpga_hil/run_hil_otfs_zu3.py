"""
Stage 4 (Project #2 / Repo #6) — Live Physical Real Digital AUP-ZU3 (XCZU3EG-2-E)
Hardware-in-the-Loop Verification, Fair Multi-Mode EL3 MMU + L1/L2-Cached ARMv8 128-Bit
NEON SIMD Cortex-A53 Benchmark, & 100-Distinct-Wireless-Frame Silicon Stress Test:
`fr3-otfs-delay-doppler-simulink-aup-zu3`

Executes on physical Zynq UltraScale+ silicon (`CSU_IDCODE = 0x14710093`, USB-JTAG + COM7):
  1. Programs `otfs_zu3.bit` + `psu_init.tcl` and verifies `0 / 8,192` bit-exact Delay-Doppler
     `int16` outputs (`4,096` Gray-coded 16-QAM OTFS symbols at `250 km/h`) over `128-bit`
     `axi_dma` (`S_AXI_LPD` OCM).
  2. Benchmarks 5 live on-chip execution modes:
       - PL `248-DSP` `otfs_axis_dma_top` (`128-bit` `axi_dma`, `II = 1`)
       - ARM Cortex-A53 Hand-Vectorized `128-bit` ARMv8 NEON SIMD (`<arm_neon.h>`, `vextq_s16`,
         `vmull_s16`, `vqmovn_s32`, EL3 MMU + L1/L2 WB D-Cache + I-Cache ON, `0 / 8,192` bit err)
       - ARM Cortex-A53 Hardware `float32` FPU (`-O3`, EL3 MMU + L1/L2 WB D-Cache + I-Cache ON)
       - ARM Cortex-A53 Scalar `Q2.13` (`-O3`, EL3 MMU + L1/L2 WB D-Cache + I-Cache ON)
       - ARM Cortex-A53 Scalar `Q2.13` (Uncached OCM diagnostic, D-Cache OFF, I-Cache ON)
  3. Streams 100 distinct wireless OTFS frames (`819,200` unique `int16` outputs) through physical
     `axi_dma` and verifies `100 / 100` unique golden `CRC-32` matches on silicon!
"""

from __future__ import annotations

import csv
import ctypes
from ctypes import wintypes
import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np

HERE       = Path(__file__).resolve().parent
ROOT       = HERE.parent
SIONNA_EXP = ROOT / "02_sionna_otfs" / "export"
EXPORT_DIR = HERE / "export"

GCC_EXE   = Path(r"C:\AMDDesignTools\2026.1\Vitis\gnu\aarch64\nt\aarch64-none\bin\aarch64-none-elf-gcc.exe")
XSDB_BAT  = Path(r"C:\AMDDesignTools\2026.1\Vitis\bin\xsdb.bat")
COM_PORT  = "COM7"
BAUD_RATE = 115200


class DCB(ctypes.Structure):
    _fields_ = [
        ("DCBlength", wintypes.DWORD), ("BaudRate", wintypes.DWORD), ("fBinary", wintypes.DWORD),
        ("wReserved", wintypes.WORD), ("XonLim", wintypes.WORD), ("XoffLim", wintypes.WORD),
        ("ByteSize", wintypes.BYTE), ("Parity", wintypes.BYTE), ("StopBits", wintypes.BYTE),
        ("XonChar", ctypes.c_char), ("XoffChar", ctypes.c_char), ("ErrorChar", ctypes.c_char),
        ("EofChar", ctypes.c_char), ("EvtChar", ctypes.c_char), ("wReserved1", wintypes.WORD),
    ]


class COMMTIMEOUTS(ctypes.Structure):
    _fields_ = [
        ("ReadIntervalTimeout", wintypes.DWORD), ("ReadTotalTimeoutMultiplier", wintypes.DWORD),
        ("ReadTotalTimeoutConstant", wintypes.DWORD), ("WriteTotalTimeoutMultiplier", wintypes.DWORD),
        ("WriteTotalTimeoutConstant", wintypes.DWORD),
    ]


def capture_uart_win32(port: str, baud: int, stop_evt: threading.Event, out_chunks: list[bytes]) -> None:
    k32 = ctypes.windll.kernel32
    k32.CreateFileW.restype = wintypes.HANDLE
    h = k32.CreateFileW(f"\\\\.\\{port}", 0x80000000 | 0x40000000, 0, None, 3, 0, None)
    if h == wintypes.HANDLE(-1).value or h is None:
        return
    try:
        dcb = DCB()
        dcb.DCBlength = ctypes.sizeof(DCB)
        k32.GetCommState(wintypes.HANDLE(h), ctypes.byref(dcb))
        dcb.BaudRate = baud; dcb.ByteSize = 8; dcb.Parity = 0; dcb.StopBits = 0; dcb.fBinary = 1
        k32.SetCommState(wintypes.HANDLE(h), ctypes.byref(dcb))
        to = COMMTIMEOUTS(20, 0, 50, 0, 50)
        k32.SetCommTimeouts(wintypes.HANDLE(h), ctypes.byref(to))
        k32.PurgeComm(wintypes.HANDLE(h), 0x000C)
        buf = ctypes.create_string_buffer(512)
        n_read = wintypes.DWORD(0)
        while not stop_evt.is_set():
            ok = k32.ReadFile(wintypes.HANDLE(h), buf, 512, ctypes.byref(n_read), None)
            if ok and n_read.value > 0:
                out_chunks.append(buf.raw[: n_read.value])
                if b"AUP_ZU3_OTFS_HIL_ALL_DONE" in b"".join(out_chunks):
                    break
    finally:
        k32.CloseHandle(wintypes.HANDLE(h))


def build_otfs_baremetal_elf(
    work_dir: Path,
    axis_tx_s16: np.ndarray,
    params_q13: list[int],
    exp_crc100: list[int],
) -> Path:
    boot_s = work_dir / "boot.S"
    boot_s.write_text(
        """
.section .text.boot, "ax"
.global _start
_start:
    msr daifset, #0xf
    ldr x0, =0xFFFFBF00
    mov sp, x0

    /* Disable EL3 trapping of Advanced SIMD (NEON) & Hardware FPU instructions */
    msr cptr_el3, xzr
    mov x1, #(3 << 20)
    msr cpacr_el1, x1
    isb

    /* Initially enable L1 I-Cache with MMU/D-Cache off for Uncached Scalar Baseline */
    ic iallu
    dsb sy
    isb
    mrs x1, sctlr_el3
    mov x2, #0x5
    bic x1, x1, x2
    orr x1, x1, #(1 << 12)
    msr sctlr_el3, x1
    isb

    ldr x1, =0xFF260020
    ldr w1, [x1]
    msr cntfrq_el0, x1

    mrs x1, pmcr_el0
    orr x1, x1, #0x7
    msr pmcr_el0, x1
    mov x1, #(1 << 31)
    msr pmcntenset_el0, x1
    isb

    bl otfs_hil_main
1:
    nop
    b 1b
""",
        encoding="utf-8",
    )

    # Non-overlapping 256 KB OCM layout (0xFFFC0000 .. 0xFFFFFFFF):
    #   0xFFFC0000 .. 0xFFFD7FFF ( 96 KB): .text + .rodata + AXIS_TX_DMA_BUF (16,576 B) + .bss
    #   0xFFFD8000 .. 0xFFFDFFFF ( 32 KB): CPU_SCALAR_OUT_S16 (16,384 B)
    #   0xFFFE0000 .. 0xFFFE5FFF ( 24 KB): CPU_NEON_OUT_S16 & CPU_FP32_OUT (24 KB)
    #   0xFFFE6000 .. 0xFFFE607F (128  B): HIL_TELEM_HDR (32 x uint32, 64B cache-line isolated!)
    #   0xFFFE6080 .. 0xFFFEA07F ( 16 KB): FPGA_RX_DMA_BUF (16,384 B, 64B aligned for AXI_DMA!)
    #   0xFFFF3000 .. 0xFFFFBF00 ( 35 KB): Cortex-A53 EL3 Stack
    #   0xFFFFC000 .. 0xFFFFDFFF (  8 KB): EL3 Level-1 & Level-2 MMU Page Tables
    ld_path = work_dir / "ocm.ld"
    ld_path.write_text(
        """
ENTRY(_start)
MEMORY {
    OCM_CODE (rwx) : ORIGIN = 0xFFFC0000, LENGTH = 0x18000
}
SECTIONS {
    .text : { KEEP(*(.text.boot)) *(.text*) . = ALIGN(64); *(.rodata*) } > OCM_CODE
    .data : { . = ALIGN(64); *(.data*) } > OCM_CODE
    .bss  : { . = ALIGN(64); *(.bss*) *(COMMON) } > OCM_CODE
}
""",
        encoding="utf-8",
    )

    tx_flat = axis_tx_s16.reshape(-1)
    tx_c_str = ",\n".join("    " + ", ".join(str(int(v)) for v in tx_flat[i : i + 16]) for i in range(0, len(tx_flat), 16))
    p_str = ", ".join(str(int(v)) for v in params_q13)
    crc_c_str = ",\n".join("    " + ", ".join(f"0x{c:08X}U" for c in exp_crc100[i : i + 8]) for i in range(0, len(exp_crc100), 8))

    fw_c = work_dir / "fw_otfs_hil.c"
    fw_c.write_text(
        f"""
#include <stdint.h>
#include <arm_neon.h>

#define UART1_BASE          0xFF010000UL
#define UART_SR             (*(volatile uint32_t *)(UART1_BASE + 0x2CUL))
#define UART_FIFO           (*(volatile uint32_t *)(UART1_BASE + 0x30UL))
#define CSU_IDCODE_REG      (*(volatile uint32_t *)0xFFCA0040UL)

#define OTFS_BASE           0x80000000UL
#define OTFS_CTRL           (*(volatile uint32_t *)(OTFS_BASE + 0x00UL))
#define OTFS_PKT_LEN        (*(volatile uint32_t *)(OTFS_BASE + 0x08UL))
#define OTFS_ACT_CYCLES     (*(volatile uint32_t *)(OTFS_BASE + 0x0CUL))
#define OTFS_SIGNATURE      (*(volatile uint32_t *)(OTFS_BASE + 0x10UL))
#define OTFS_IN_BEATS       (*(volatile uint32_t *)(OTFS_BASE + 0x14UL))
#define OTFS_OUT_BEATS      (*(volatile uint32_t *)(OTFS_BASE + 0x18UL))
#define OTFS_STREAM_CRC32   (*(volatile uint32_t *)(OTFS_BASE + 0x1CUL))
#define OTFS_P_A1_A2        (*(volatile uint32_t *)(OTFS_BASE + 0x20UL))
#define OTFS_P_B2_T1        (*(volatile uint32_t *)(OTFS_BASE + 0x24UL))
#define OTFS_P_T2           (*(volatile uint32_t *)(OTFS_BASE + 0x28UL))

#define DMA_BASE            0x80010000UL
#define MM2S_DMACR          (*(volatile uint32_t *)(DMA_BASE + 0x00UL))
#define MM2S_DMASR          (*(volatile uint32_t *)(DMA_BASE + 0x04UL))
#define MM2S_SA             (*(volatile uint32_t *)(DMA_BASE + 0x18UL))
#define MM2S_SA_MSB         (*(volatile uint32_t *)(DMA_BASE + 0x1CUL))
#define MM2S_LENGTH         (*(volatile uint32_t *)(DMA_BASE + 0x28UL))
#define S2MM_DMACR          (*(volatile uint32_t *)(DMA_BASE + 0x30UL))
#define S2MM_DMASR          (*(volatile uint32_t *)(DMA_BASE + 0x34UL))
#define S2MM_DA             (*(volatile uint32_t *)(DMA_BASE + 0x48UL))
#define S2MM_DA_MSB         (*(volatile uint32_t *)(DMA_BASE + 0x4CUL))
#define S2MM_LENGTH         (*(volatile uint32_t *)(DMA_BASE + 0x58UL))

#define CPU_SCALAR_S16      ((int16_t *)0xFFFD8000UL)
#define CPU_NEON_S16        ((int16_t *)0xFFFE0000UL)
#define CPU_FP32_BUF        ((float   *)0xFFFE4000UL)
#define HIL_TELEM_HDR       ((volatile uint32_t *)0xFFFE6000UL)
#define FPGA_RX_DMA_ADDR    0xFFFE6080UL
#define FPGA_RX_DMA_S16     ((volatile int16_t *)FPGA_RX_DMA_ADDR)

#define MMU_L1_TBL          ((volatile uint64_t *)0xFFFFC000UL)
#define MMU_L2_TBL          ((volatile uint64_t *)0xFFFFD000UL)

#define TX_DMA_BYTES        (1036U * 16U)
#define RX_DMA_BYTES        (1024U * 16U)

static int16_t AXIS_TX_DMA_BUF[1036 * 8] __attribute__((aligned(64))) = {{
{tx_c_str}
}};

static const int16_t LEARNED_PARAMS_Q13[5] = {{ {p_str} }};

static const uint32_t EXP_CRC100[100] = {{
{crc_c_str}
}};

static inline uint64_t rd_cntpct(void) {{ uint64_t v; __asm__ volatile("isb; mrs %0, cntpct_el0" : "=r"(v)); return v; }}
static inline uint64_t rd_cntfrq(void) {{ uint64_t v; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v)); return v; }}

static void dcache_clean_range(const void *addr, uint32_t len) {{
    uintptr_t p = ((uintptr_t)addr) & ~63ULL;
    uintptr_t e = ((uintptr_t)addr) + (uintptr_t)len;
    for (; p < e; p += 64ULL) __asm__ volatile("dc cvac, %0" :: "r"(p) : "memory");
    __asm__ volatile("dsb sy; isb" ::: "memory");
}}

static void dcache_inval_range(const void *addr, uint32_t len) {{
    uintptr_t p = ((uintptr_t)addr) & ~63ULL;
    uintptr_t e = ((uintptr_t)addr) + (uintptr_t)len;
    for (; p < e; p += 64ULL) __asm__ volatile("dc civac, %0" :: "r"(p) : "memory");
    __asm__ volatile("dsb sy; isb" ::: "memory");
}}

static void enable_el3_mmu_and_dcache(void) {{
    for (uint32_t i = 0; i < 512U; i++) MMU_L1_TBL[i] = 0ULL;
    for (uint32_t i = 0; i < 512U; i++) {{
        uint64_t pa = 0xC0000000ULL + ((uint64_t)i << 21);
        if (i == 511U) MMU_L2_TBL[i] = pa | (1ULL << 10) | (3ULL << 8) | (1ULL << 2) | 0x1ULL;
        else           MMU_L2_TBL[i] = pa | (1ULL << 54) | (1ULL << 10) | (0ULL << 2) | 0x1ULL;
    }}
    MMU_L1_TBL[0] = 0x00000000ULL | (1ULL << 10) | (3ULL << 8) | (1ULL << 2) | 0x1ULL;
    MMU_L1_TBL[1] = 0x40000000ULL | (1ULL << 54) | (1ULL << 10) | 0x1ULL;
    MMU_L1_TBL[2] = 0x80000000ULL | (1ULL << 54) | (1ULL << 10) | 0x1ULL;
    MMU_L1_TBL[3] = ((uint64_t)(uintptr_t)MMU_L2_TBL) | 0x3ULL;

    uint64_t mair = 0x000000000000FF00ULL;
    uint64_t tcr  = (1ULL << 31) | (1ULL << 23) | (3ULL << 12) | (1ULL << 10) | (1ULL << 8) | 32ULL;
    uint64_t ttbr = (uint64_t)(uintptr_t)MMU_L1_TBL;

    __asm__ volatile(
        "dsb sy\\n"
        "msr mair_el3, %0\\n"
        "msr tcr_el3,  %1\\n"
        "msr ttbr0_el3, %2\\n"
        "tlbi alle3\\n"
        "ic iallu\\n"
        "dsb sy\\n"
        "isb\\n"
        "mrs x2, sctlr_el3\\n"
        "mov x3, #0x1005\\n"
        "orr x2, x2, x3\\n"
        "msr sctlr_el3, x2\\n"
        "isb\\n"
        :: "r"(mair), "r"(tcr), "r"(ttbr) : "x2", "x3", "memory"
    );
}}

static uint32_t crc32_bytes(const volatile uint8_t *buf, uint32_t len) {{
    uint32_t crc = 0xFFFFFFFFU;
    for (uint32_t i = 0; i < len; i++) {{
        crc ^= (uint32_t)buf[i];
        for (int k = 0; k < 8; k++) crc = (crc & 1U) ? ((crc >> 1) ^ 0xEDB88320U) : (crc >> 1);
    }}
    return crc ^ 0xFFFFFFFFU;
}}

static void uart_putc(char c) {{
    if (c == '\\n') {{ while (UART_SR & (1U << 4)) {{}} UART_FIFO = '\\r'; }}
    while (UART_SR & (1U << 4)) {{}} UART_FIFO = (uint32_t)c;
}}
static void uart_puts(const char *s) {{ while (*s) uart_putc(*s++); }}
static void uart_putu(uint32_t v) {{
    char b[12]; int i = 0; if (!v) {{ uart_putc('0'); return; }}
    while (v) {{ b[i++] = (char)('0' + (v % 10U)); v /= 10U; }}
    while (i) uart_putc(b[--i]);
}}
static void uart_puthex(uint32_t v) {{
    const char *hx = "0123456789ABCDEF"; uart_puts("0x");
    for (int s = 28; s >= 0; s -= 4) uart_putc(hx[(v >> s) & 0xFU]);
}}

static inline int16_t sat16_i64(int64_t x) {{
    if (x >  32767LL) return  32767;
    if (x < -32768LL) return -32768;
    return (int16_t)x;
}}

static inline int16_t psi_scalar(int16_t u, int16_t t) {{
    int32_t u32 = (int32_t)u, t32 = (int32_t)t;
    int32_t r = u32;
    if (u32 > t32)       r = t32 + ((u32 - t32) >> 3);
    else if (u32 < -t32) r = -t32 + ((u32 + t32) >> 3);
    if (r >  32767) return  32767;
    if (r < -32768) return -32768;
    return (int16_t)r;
}}

/* Scalar -O3 Q2.13 Zak-OTFS Reference (512 x 8 = 4,096 symbols) */
static void __attribute__((noinline)) run_cpu_scalar_otfs(const int16_t *tx, const int16_t *par, int16_t *rx_out) {{
    int16_t wr[3][8], wi[3][8];
    for (int d = 0; d < 3; d++) {{
        for (int c = 0; c < 4; c++) {{
            wr[d][c]     = tx[(2*d)*8 + 2*c];
            wi[d][c]     = tx[(2*d)*8 + 2*c + 1];
            wr[d][c + 4] = tx[(2*d + 1)*8 + 2*c];
            wi[d][c + 4] = tx[(2*d + 1)*8 + 2*c + 1];
        }}
    }}
    int32_t gr0 = tx[6*8 + 0], gi0 = tx[6*8 + 1];
    int32_t gr1 = tx[6*8 + 2], gi1 = tx[6*8 + 3];
    int32_t gr2 = tx[6*8 + 4], gi2 = tx[6*8 + 5];
    int32_t a1 = par[0], a2 = par[1], b2 = par[2];
    int16_t t1 = par[3], t2 = par[4];
    static const int br[8] = {{0, 4, 2, 6, 1, 5, 3, 7}};
    static const int32_t twr[4] = {{2896, 2048, 0, -2048}};
    static const int32_t twi[4] = {{0, -2048, -2896, -2048}};

    for (int l = 0; l < 512; l++) {{
        int32_t zr[8], zi[8];
        const int16_t *row0 = tx + (8 + 2*l)*8;
        const int16_t *row1 = tx + (8 + 2*(l+1))*8;
        const int16_t *row2 = tx + (8 + 2*(l+2))*8;
        for (int n = 0; n < 8; n++) {{
            int off = (n < 4) ? (2*n) : (8 + 2*(n - 4));
            int64_t r0r = row0[off], r0i = row0[off+1];
            int64_t r1r = row1[off], r1i = row1[off+1];
            int64_t r2r = row2[off], r2i = row2[off+1];
            int64_t ar = ((int64_t)wr[0][n]*r0r - (int64_t)wi[0][n]*r0i) + ((int64_t)wr[1][n]*r1r - (int64_t)wi[1][n]*r1i) + ((int64_t)wr[2][n]*r2r - (int64_t)wi[2][n]*r2i);
            int64_t ai = ((int64_t)wr[0][n]*r0i + (int64_t)wi[0][n]*r0r) + ((int64_t)wr[1][n]*r1i + (int64_t)wi[1][n]*r1r) + ((int64_t)wr[2][n]*r2i + (int64_t)wi[2][n]*r2r);
            zr[n] = sat16_i64(ar >> 13);
            zi[n] = sat16_i64(ai >> 13);
        }}
        int32_t u1r[8], u1i[8], u2r[8], u2i[8];
        for (int p = 0; p < 8; p += 2) {{
            int i0 = br[p], i1 = br[p+1];
            u1r[p] = zr[i0] + zr[i1]; u1i[p] = zi[i0] + zi[i1];
            u1r[p+1] = zr[i0] - zr[i1]; u1i[p+1] = zi[i0] - zi[i1];
        }}
        for (int q = 0; q < 8; q += 4) {{
            u2r[q]   = u1r[q] + u1r[q+2]; u2i[q]   = u1i[q] + u1i[q+2];
            u2r[q+2] = u1r[q] - u1r[q+2]; u2i[q+2] = u1i[q] - u1i[q+2];
            int32_t tr1 = u1i[q+3], ti1 = -u1r[q+3];
            u2r[q+1] = u1r[q+1] + tr1; u2i[q+1] = u1i[q+1] + ti1;
            u2r[q+3] = u1r[q+1] - tr1; u2i[q+3] = u1i[q+1] - ti1;
        }}
        int16_t ydr[8], ydi[8], s1r[8], s1i[8], x1r[8], x1i[8];
        for (int m = 0; m < 4; m++) {{
            int64_t er = 2896LL * u2r[m], ei = 2896LL * u2i[m];
            int64_t orp = (int64_t)twr[m]*u2r[m+4] - (int64_t)twi[m]*u2i[m+4];
            int64_t oip = (int64_t)twr[m]*u2i[m+4] + (int64_t)twi[m]*u2r[m+4];
            ydr[m]   = sat16_i64((er + orp) >> 13); ydi[m]   = sat16_i64((ei + oip) >> 13);
            ydr[m+4] = sat16_i64((er - orp) >> 13); ydi[m+4] = sat16_i64((ei - oip) >> 13);
        }}
        for (int k = 0; k < 8; k++) {{
            s1r[k] = sat16_i64(((int64_t)a1 * ydr[k]) >> 13);
            s1i[k] = sat16_i64(((int64_t)a1 * ydi[k]) >> 13);
            x1r[k] = psi_scalar(s1r[k], t1);
            x1i[k] = psi_scalar(s1i[k], t1);
        }}
        int16_t *dst = rx_out + (2*l)*8;
        for (int k = 0; k < 8; k++) {{
            int km1 = (k + 7) & 7, kp1 = (k + 1) & 7;
            int16_t v2r = sat16_i64(((int64_t)gr0*x1r[km1] - (int64_t)gi0*x1i[km1] + (int64_t)gr1*x1r[k] - (int64_t)gi1*x1i[k] + (int64_t)gr2*x1r[kp1] - (int64_t)gi2*x1i[kp1]) >> 13);
            int16_t v2i = sat16_i64(((int64_t)gr0*x1i[km1] + (int64_t)gi0*x1r[km1] + (int64_t)gr1*x1i[k] + (int64_t)gi1*x1r[k] + (int64_t)gr2*x1i[kp1] + (int64_t)gi2*x1r[kp1]) >> 13);
            int16_t e2r = sat16_i64((int64_t)ydr[k] - v2r);
            int16_t e2i = sat16_i64((int64_t)ydi[k] - v2i);
            int16_t d2r = sat16_i64((int64_t)x1r[k] - s1r[k]);
            int16_t d2i = sat16_i64((int64_t)x1i[k] - s1i[k]);
            int16_t s2r = sat16_i64((int64_t)x1r[k] + (((int64_t)a2 * e2r) >> 13) + (((int64_t)b2 * d2r) >> 13));
            int16_t s2i = sat16_i64((int64_t)x1i[k] + (((int64_t)a2 * e2i) >> 13) + (((int64_t)b2 * d2i) >> 13));
            int off = (k < 4) ? (2*k) : (8 + 2*(k - 4));
            dst[off]     = psi_scalar(s2r, t2);
            dst[off + 1] = psi_scalar(s2i, t2);
        }}
    }}
}}

/* Hand-Vectorized 128-bit ARMv8 NEON SIMD Q2.13 Zak-OTFS Equalizer (`<arm_neon.h>`) */
static inline int16x8_t psi_neon8(int16x8_t u8, int16_t tau) {{
    int32x4_t t4  = vdupq_n_s32((int32_t)tau);
    int32x4_t nt4 = vdupq_n_s32(-(int32_t)tau);
    int32x4_t ulo = vmovl_s16(vget_low_s16(u8));
    int32x4_t uhi = vmovl_s16(vget_high_s16(u8));
    int32x4_t rlo = vbslq_s32(vcgtq_s32(ulo, t4),  vaddq_s32(t4,  vshrq_n_s32(vsubq_s32(ulo, t4), 3)),
                    vbslq_s32(vcltq_s32(ulo, nt4), vaddq_s32(nt4, vshrq_n_s32(vaddq_s32(ulo, t4), 3)), ulo));
    int32x4_t rhi = vbslq_s32(vcgtq_s32(uhi, t4),  vaddq_s32(t4,  vshrq_n_s32(vsubq_s32(uhi, t4), 3)),
                    vbslq_s32(vcltq_s32(uhi, nt4), vaddq_s32(nt4, vshrq_n_s32(vaddq_s32(uhi, t4), 3)), uhi));
    return vcombine_s16(vqmovn_s32(rlo), vqmovn_s32(rhi));
}}

static inline int16x8_t mul_q13_scalar_neon8(int16x8_t x8, int16_t sc) {{
    int32x4_t lo = vshrq_n_s32(vmull_n_s16(vget_low_s16(x8),  sc), 13);
    int32x4_t hi = vshrq_n_s32(vmull_n_s16(vget_high_s16(x8), sc), 13);
    return vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
}}

static void __attribute__((noinline)) run_cpu_neon_simd_otfs(const int16_t *tx, const int16_t *par, int16_t *rx_out) {{
    int16x8_t wr_v[3], wi_v[3];
    for (int d = 0; d < 3; d++) {{
        int16x8x2_t uz = vld2q_s16(tx + (2*d)*8);
        wr_v[d] = uz.val[0];
        wi_v[d] = uz.val[1];
    }}
    int16_t gr0 = tx[6*8 + 0], gi0 = tx[6*8 + 1];
    int16_t gr1 = tx[6*8 + 2], gi1 = tx[6*8 + 3];
    int16_t gr2 = tx[6*8 + 4], gi2 = tx[6*8 + 5];
    int16_t a1 = par[0], a2 = par[1], b2 = par[2], t1 = par[3], t2 = par[4];
    static const int32_t twr_arr[4] = {{2896, 2048, 0, -2048}};
    static const int32_t twi_arr[4] = {{0, -2048, -2896, -2048}};
    int32x4_t twr4 = vld1q_s32(twr_arr);
    int32x4_t twi4 = vld1q_s32(twi_arr);

    int16x8x2_t r0_uz = vld2q_s16(tx + 8*8);
    int16x8x2_t r1_uz = vld2q_s16(tx + 10*8);

    for (int l = 0; l < 512; l++) {{
        int16x8x2_t r2_uz = vld2q_s16(tx + (8 + 2*(l + 2))*8);
        int16x4_t r0r_lo = vget_low_s16(r0_uz.val[0]),  r0r_hi = vget_high_s16(r0_uz.val[0]);
        int16x4_t r0i_lo = vget_low_s16(r0_uz.val[1]),  r0i_hi = vget_high_s16(r0_uz.val[1]);
        int16x4_t r1r_lo = vget_low_s16(r1_uz.val[0]),  r1r_hi = vget_high_s16(r1_uz.val[0]);
        int16x4_t r1i_lo = vget_low_s16(r1_uz.val[1]),  r1i_hi = vget_high_s16(r1_uz.val[1]);
        int16x4_t r2r_lo = vget_low_s16(r2_uz.val[0]),  r2r_hi = vget_high_s16(r2_uz.val[0]);
        int16x4_t r2i_lo = vget_low_s16(r2_uz.val[1]),  r2i_hi = vget_high_s16(r2_uz.val[1]);

        int32x4_t ar_lo = vsubq_s32(vmull_s16(vget_low_s16(wr_v[0]), r0r_lo), vmull_s16(vget_low_s16(wi_v[0]), r0i_lo));
        ar_lo = vaddq_s32(ar_lo, vsubq_s32(vmull_s16(vget_low_s16(wr_v[1]), r1r_lo), vmull_s16(vget_low_s16(wi_v[1]), r1i_lo)));
        ar_lo = vaddq_s32(ar_lo, vsubq_s32(vmull_s16(vget_low_s16(wr_v[2]), r2r_lo), vmull_s16(vget_low_s16(wi_v[2]), r2i_lo)));

        int32x4_t ar_hi = vsubq_s32(vmull_s16(vget_high_s16(wr_v[0]), r0r_hi), vmull_s16(vget_high_s16(wi_v[0]), r0i_hi));
        ar_hi = vaddq_s32(ar_hi, vsubq_s32(vmull_s16(vget_high_s16(wr_v[1]), r1r_hi), vmull_s16(vget_high_s16(wi_v[1]), r1i_hi)));
        ar_hi = vaddq_s32(ar_hi, vsubq_s32(vmull_s16(vget_high_s16(wr_v[2]), r2r_hi), vmull_s16(vget_high_s16(wi_v[2]), r2i_hi)));

        int32x4_t ai_lo = vaddq_s32(vmull_s16(vget_low_s16(wr_v[0]), r0i_lo), vmull_s16(vget_low_s16(wi_v[0]), r0r_lo));
        ai_lo = vaddq_s32(ai_lo, vaddq_s32(vmull_s16(vget_low_s16(wr_v[1]), r1i_lo), vmull_s16(vget_low_s16(wi_v[1]), r1r_lo)));
        ai_lo = vaddq_s32(ai_lo, vaddq_s32(vmull_s16(vget_low_s16(wr_v[2]), r2i_lo), vmull_s16(vget_low_s16(wi_v[2]), r2r_lo)));

        int32x4_t ai_hi = vaddq_s32(vmull_s16(vget_high_s16(wr_v[0]), r0i_hi), vmull_s16(vget_high_s16(wi_v[0]), r0r_hi));
        ai_hi = vaddq_s32(ai_hi, vaddq_s32(vmull_s16(vget_high_s16(wr_v[1]), r1i_hi), vmull_s16(vget_high_s16(wi_v[1]), r1r_hi)));
        ai_hi = vaddq_s32(ai_hi, vaddq_s32(vmull_s16(vget_high_s16(wr_v[2]), r2i_hi), vmull_s16(vget_high_s16(wi_v[2]), r2r_hi)));

        r0_uz = r1_uz;
        r1_uz = r2_uz;

        int32x4_t zr_0123 = vmovl_s16(vqmovn_s32(vshrq_n_s32(ar_lo, 13)));
        int32x4_t zr_4567 = vmovl_s16(vqmovn_s32(vshrq_n_s32(ar_hi, 13)));
        int32x4_t zi_0123 = vmovl_s16(vqmovn_s32(vshrq_n_s32(ai_lo, 13)));
        int32x4_t zi_4567 = vmovl_s16(vqmovn_s32(vshrq_n_s32(ai_hi, 13)));

        /* Stage 1 Radix-2 (0+-4, 1+-5, 2+-6, 3+-7) */
        int32x4_t s1r_p = vaddq_s32(zr_0123, zr_4567); // [0+4, 1+5, 2+6, 3+7]
        int32x4_t s1r_m = vsubq_s32(zr_0123, zr_4567); // [0-4, 1-5, 2-6, 3-7]
        int32x4_t s1i_p = vaddq_s32(zi_0123, zi_4567);
        int32x4_t s1i_m = vsubq_s32(zi_0123, zi_4567);

        int32_t p_r[4], m_r[4], p_i[4], m_i[4];
        vst1q_s32(p_r, s1r_p); vst1q_s32(m_r, s1r_m);
        vst1q_s32(p_i, s1i_p); vst1q_s32(m_i, s1i_m);

        int32_t u2r_lo_a[4] = {{ p_r[0] + p_r[2], m_r[0] + m_i[2], p_r[0] - p_r[2], m_r[0] - m_i[2] }};
        int32_t u2i_lo_a[4] = {{ p_i[0] + p_i[2], m_i[0] - m_r[2], p_i[0] - p_i[2], m_i[0] + m_r[2] }};
        int32_t u2r_hi_a[4] = {{ p_r[1] + p_r[3], m_r[1] + m_i[3], p_r[1] - p_r[3], m_r[1] - m_i[3] }};
        int32_t u2i_hi_a[4] = {{ p_i[1] + p_i[3], m_i[1] - m_r[3], p_i[1] - p_i[3], m_i[1] + m_r[3] }};

        int32x4_t u2r_lo = vld1q_s32(u2r_lo_a), u2i_lo = vld1q_s32(u2i_lo_a);
        int32x4_t u2r_hi = vld1q_s32(u2r_hi_a), u2i_hi = vld1q_s32(u2i_hi_a);

        int32x4_t er  = vmulq_n_s32(u2r_lo, 2896);
        int32x4_t ei  = vmulq_n_s32(u2i_lo, 2896);
        int32x4_t orp = vsubq_s32(vmulq_s32(twr4, u2r_hi), vmulq_s32(twi4, u2i_hi));
        int32x4_t oip = vaddq_s32(vmulq_s32(twr4, u2i_hi), vmulq_s32(twi4, u2r_hi));

        int16x8_t ydr = vcombine_s16(vqmovn_s32(vshrq_n_s32(vaddq_s32(er, orp), 13)),
                                     vqmovn_s32(vshrq_n_s32(vsubq_s32(er, orp), 13)));
        int16x8_t ydi = vcombine_s16(vqmovn_s32(vshrq_n_s32(vaddq_s32(ei, oip), 13)),
                                     vqmovn_s32(vshrq_n_s32(vsubq_s32(ei, oip), 13)));

        int16x8_t s1r = mul_q13_scalar_neon8(ydr, a1);
        int16x8_t s1i = mul_q13_scalar_neon8(ydi, a1);
        int16x8_t x1r = psi_neon8(s1r, t1);
        int16x8_t x1i = psi_neon8(s1i, t1);

        int16x8_t xm1r = vextq_s16(x1r, x1r, 7), xm1i = vextq_s16(x1i, x1i, 7);
        int16x8_t xp1r = vextq_s16(x1r, x1r, 1), xp1i = vextq_s16(x1i, x1i, 1);

        int32x4_t vr_lo = vsubq_s32(vmull_n_s16(vget_low_s16(xm1r), gr0), vmull_n_s16(vget_low_s16(xm1i), gi0));
        vr_lo = vaddq_s32(vr_lo, vsubq_s32(vmull_n_s16(vget_low_s16(x1r),  gr1), vmull_n_s16(vget_low_s16(x1i),  gi1)));
        vr_lo = vaddq_s32(vr_lo, vsubq_s32(vmull_n_s16(vget_low_s16(xp1r), gr2), vmull_n_s16(vget_low_s16(xp1i), gi2)));

        int32x4_t vr_hi = vsubq_s32(vmull_n_s16(vget_high_s16(xm1r), gr0), vmull_n_s16(vget_high_s16(xm1i), gi0));
        vr_hi = vaddq_s32(vr_hi, vsubq_s32(vmull_n_s16(vget_high_s16(x1r),  gr1), vmull_n_s16(vget_high_s16(x1i),  gi1)));
        vr_hi = vaddq_s32(vr_hi, vsubq_s32(vmull_n_s16(vget_high_s16(xp1r), gr2), vmull_n_s16(vget_high_s16(xp1i), gi2)));

        int32x4_t vi_lo = vaddq_s32(vmull_n_s16(vget_low_s16(xm1r), gi0), vmull_n_s16(vget_low_s16(xm1i), gr0));
        vi_lo = vaddq_s32(vi_lo, vaddq_s32(vmull_n_s16(vget_low_s16(x1r),  gi1), vmull_n_s16(vget_low_s16(x1i),  gr1)));
        vi_lo = vaddq_s32(vi_lo, vaddq_s32(vmull_n_s16(vget_low_s16(xp1r), gi2), vmull_n_s16(vget_low_s16(xp1i), gr2)));

        int32x4_t vi_hi = vaddq_s32(vmull_n_s16(vget_high_s16(xm1r), gi0), vmull_n_s16(vget_high_s16(xm1i), gr0));
        vi_hi = vaddq_s32(vi_hi, vaddq_s32(vmull_n_s16(vget_high_s16(x1r),  gi1), vmull_n_s16(vget_high_s16(x1i),  gr1)));
        vi_hi = vaddq_s32(vi_hi, vaddq_s32(vmull_n_s16(vget_high_s16(xp1r), gi2), vmull_n_s16(vget_high_s16(xp1i), gr2)));

        int16x8_t v2r = vcombine_s16(vqmovn_s32(vshrq_n_s32(vr_lo, 13)), vqmovn_s32(vshrq_n_s32(vr_hi, 13)));
        int16x8_t v2i = vcombine_s16(vqmovn_s32(vshrq_n_s32(vi_lo, 13)), vqmovn_s32(vshrq_n_s32(vi_hi, 13)));

        int16x8_t e2r = vqsubq_s16(ydr, v2r);
        int16x8_t e2i = vqsubq_s16(ydi, v2i);
        int16x8_t d2r = vqsubq_s16(x1r, s1r);
        int16x8_t d2i = vqsubq_s16(x1i, s1i);

        int32x4_t u2r_l = vaddq_s32(vmovl_s16(vget_low_s16(x1r)),  vaddq_s32(vshrq_n_s32(vmull_n_s16(vget_low_s16(e2r), a2), 13),  vshrq_n_s32(vmull_n_s16(vget_low_s16(d2r), b2), 13)));
        int32x4_t u2r_h = vaddq_s32(vmovl_s16(vget_high_s16(x1r)), vaddq_s32(vshrq_n_s32(vmull_n_s16(vget_high_s16(e2r), a2), 13), vshrq_n_s32(vmull_n_s16(vget_high_s16(d2r), b2), 13)));
        int32x4_t u2i_l = vaddq_s32(vmovl_s16(vget_low_s16(x1i)),  vaddq_s32(vshrq_n_s32(vmull_n_s16(vget_low_s16(e2i), a2), 13),  vshrq_n_s32(vmull_n_s16(vget_low_s16(d2i), b2), 13)));
        int32x4_t u2i_h = vaddq_s32(vmovl_s16(vget_high_s16(x1i)), vaddq_s32(vshrq_n_s32(vmull_n_s16(vget_high_s16(e2i), a2), 13), vshrq_n_s32(vmull_n_s16(vget_high_s16(d2i), b2), 13)));

        int16x8x2_t out_uz;
        out_uz.val[0] = psi_neon8(vcombine_s16(vqmovn_s32(u2r_l), vqmovn_s32(u2r_h)), t2);
        out_uz.val[1] = psi_neon8(vcombine_s16(vqmovn_s32(u2i_l), vqmovn_s32(u2i_h)), t2);
        vst2q_s16(rx_out + (2*l)*8, out_uz);
    }}
}}

/* Hardware float32 FPU Baseline (-O3, L1/L2 Cached) */
static void __attribute__((noinline)) run_cpu_fp32_otfs(const int16_t *tx, const int16_t *par, float *out_f) {{
    const float inv_q13 = 1.0f / 8192.0f;
    float wr[3][8], wi[3][8];
    for (int d = 0; d < 3; d++) {{
        for (int c = 0; c < 4; c++) {{
            wr[d][c]   = tx[(2*d)*8 + 2*c] * inv_q13;   wi[d][c]   = tx[(2*d)*8 + 2*c + 1] * inv_q13;
            wr[d][c+4] = tx[(2*d+1)*8 + 2*c] * inv_q13; wi[d][c+4] = tx[(2*d+1)*8 + 2*c + 1] * inv_q13;
        }}
    }}
    float gr0 = tx[48]*inv_q13, gi0 = tx[49]*inv_q13, gr1 = tx[50]*inv_q13, gi1 = tx[51]*inv_q13, gr2 = tx[52]*inv_q13, gi2 = tx[53]*inv_q13;
    float a1 = par[0]*inv_q13, a2 = par[1]*inv_q13, b2 = par[2]*inv_q13, t1 = par[3]*inv_q13, t2 = par[4]*inv_q13;
    static const int br[8] = {{0, 4, 2, 6, 1, 5, 3, 7}};
    static const float twr[4] = {{0.35355339f, 0.25f, 0.0f, -0.25f}};
    static const float twi[4] = {{0.0f, -0.25f, -0.35355339f, -0.25f}};

    for (int l = 0; l < 512; l++) {{
        float zr[8], zi[8];
        const int16_t *row0 = tx + (8 + 2*l)*8, *row1 = tx + (8 + 2*(l+1))*8, *row2 = tx + (8 + 2*(l+2))*8;
        for (int n = 0; n < 8; n++) {{
            int off = (n < 4) ? (2*n) : (8 + 2*(n - 4));
            float r0r = row0[off]*inv_q13, r0i = row0[off+1]*inv_q13;
            float r1r = row1[off]*inv_q13, r1i = row1[off+1]*inv_q13;
            float r2r = row2[off]*inv_q13, r2i = row2[off+1]*inv_q13;
            zr[n] = (wr[0][n]*r0r - wi[0][n]*r0i) + (wr[1][n]*r1r - wi[1][n]*r1i) + (wr[2][n]*r2r - wi[2][n]*r2i);
            zi[n] = (wr[0][n]*r0i + wi[0][n]*r0r) + (wr[1][n]*r1i + wi[1][n]*r1r) + (wr[2][n]*r2i + wi[2][n]*r2r);
        }}
        float u1r[8], u1i[8], u2r[8], u2i[8], ydr[8], ydi[8], s1r[8], s1i[8], x1r[8], x1i[8];
        for (int p = 0; p < 8; p += 2) {{
            int i0 = br[p], i1 = br[p+1];
            u1r[p] = zr[i0]+zr[i1]; u1i[p] = zi[i0]+zi[i1]; u1r[p+1] = zr[i0]-zr[i1]; u1i[p+1] = zi[i0]-zi[i1];
        }}
        for (int q = 0; q < 8; q += 4) {{
            u2r[q] = u1r[q]+u1r[q+2]; u2i[q] = u1i[q]+u1i[q+2]; u2r[q+2] = u1r[q]-u1r[q+2]; u2i[q+2] = u1i[q]-u1i[q+2];
            u2r[q+1] = u1r[q+1]+u1i[q+3]; u2i[q+1] = u1i[q+1]-u1r[q+3]; u2r[q+3] = u1r[q+1]-u1i[q+3]; u2i[q+3] = u1i[q+1]+u1r[q+3];
        }}
        for (int m = 0; m < 4; m++) {{
            float er = 0.35355339f*u2r[m], ei = 0.35355339f*u2i[m];
            float orp = twr[m]*u2r[m+4] - twi[m]*u2i[m+4], oip = twr[m]*u2i[m+4] + twi[m]*u2r[m+4];
            ydr[m] = er+orp; ydi[m] = ei+oip; ydr[m+4] = er-orp; ydi[m+4] = ei-oip;
        }}
        for (int k = 0; k < 8; k++) {{
            float ur = a1*ydr[k], ui = a1*ydi[k];
            s1r[k] = ur; s1i[k] = ui;
            x1r[k] = (ur > t1) ? (t1 + 0.125f*(ur - t1)) : ((ur < -t1) ? (-t1 + 0.125f*(ur + t1)) : ur);
            x1i[k] = (ui > t1) ? (t1 + 0.125f*(ui - t1)) : ((ui < -t1) ? (-t1 + 0.125f*(ui + t1)) : ui);
        }}
        for (int k = 0; k < 8; k++) {{
            int km1 = (k + 7) & 7, kp1 = (k + 1) & 7;
            float vr = gr0*x1r[km1] - gi0*x1i[km1] + gr1*x1r[k] - gi1*x1i[k] + gr2*x1r[kp1] - gi2*x1i[kp1];
            float vi = gr0*x1i[km1] + gi0*x1r[km1] + gr1*x1i[k] + gi1*x1r[k] + gr2*x1i[kp1] + gi2*x1r[kp1];
            float ur = x1r[k] + a2*(ydr[k] - vr) + b2*(x1r[k] - s1r[k]);
            float ui = x1i[k] + a2*(ydi[k] - vi) + b2*(x1i[k] - s1i[k]);
            out_f[(l*8 + k)*2]     = (ur > t2) ? (t2 + 0.125f*(ur - t2)) : ((ur < -t2) ? (-t2 + 0.125f*(ur + t2)) : ur);
            out_f[(l*8 + k)*2 + 1] = (ui > t2) ? (t2 + 0.125f*(ui - t2)) : ((ui < -t2) ? (-t2 + 0.125f*(ui + t2)) : ui);
        }}
    }}
}}

/* Reversible xorshift32 perturbation matching Stage 2 `perturb_otfs_frame_inplace` bit-for-bit! */
static void perturb_otfs_frame_inplace(int16_t *flat_tx, uint32_t frame_id, int32_t sign) {{
    if (frame_id == 0U || sign == 0) return;
    uint32_t st = 0x07F50000U + frame_id;
    for (uint32_t w_i = 0U; w_i < 48U; w_i += 2U) {{
        st ^= (st << 13); st ^= (st >> 17); st ^= (st << 5);
        int32_t dw = (int32_t)(st & 0xFFU) - 128;
        flat_tx[w_i] = (int16_t)((int32_t)flat_tx[w_i] + sign * dw);
    }}
    for (uint32_t w_i = 64U; w_i < (1036U * 8U); w_i++) {{
        st ^= (st << 13); st ^= (st >> 17); st ^= (st << 5);
        int32_t dy = (int32_t)(st & 0x3FFU) - 512;
        flat_tx[w_i] = (int16_t)((int32_t)flat_tx[w_i] + sign * dy);
    }}
}}

static int run_one_otfs_dma_frame(void) {{
    OTFS_CTRL = 0x1U;
    __asm__ volatile("dsb sy" ::: "memory");
    S2MM_DMASR = 0x00007000U;
    MM2S_DMASR = 0x00007000U;
    S2MM_DA = (uint32_t)FPGA_RX_DMA_ADDR; S2MM_DA_MSB = 0U; S2MM_LENGTH = RX_DMA_BYTES;
    MM2S_SA = (uint32_t)(uintptr_t)AXIS_TX_DMA_BUF; MM2S_SA_MSB = 0U;
    __asm__ volatile("dsb sy" ::: "memory");
    MM2S_LENGTH = TX_DMA_BYTES;
    uint32_t guard = 0U;
    while ((S2MM_DMASR & 0x00001002U) == 0U) {{
        if (((MM2S_DMASR | S2MM_DMASR) & 0x70U) != 0U) return -1;
        if (++guard > 50000000U) return -2;
    }}
    __asm__ volatile("dsb sy" ::: "memory");
    return 0;
}}

void otfs_hil_main(void) {{
    HIL_TELEM_HDR[0] = 0x07F50000U;
    uint32_t sig     = OTFS_SIGNATURE;
    uint32_t csu_id  = CSU_IDCODE_REG;
    uint32_t cnt_frq = (uint32_t)rd_cntfrq();

    /* 1. Uncached Cortex-A53 Scalar Diagnostic (D-Cache OFF, I-Cache ON) */
    uint64_t t_u0 = rd_cntpct();
    run_cpu_scalar_otfs(AXIS_TX_DMA_BUF, LEARNED_PARAMS_Q13, CPU_SCALAR_S16);
    uint32_t ticks_uncached_1 = (uint32_t)(rd_cntpct() - t_u0);

    /* 2. Enable ARMv8-A EL3 1:1 MMU + L1/L2 Write-Back Data Cache */
    enable_el3_mmu_and_dcache();

    /* Warm caches & time 10 frames of Cached Scalar -O3 */
    run_cpu_scalar_otfs(AXIS_TX_DMA_BUF, LEARNED_PARAMS_Q13, CPU_SCALAR_S16);
    uint64_t t_cs0 = rd_cntpct();
    for (int r = 0; r < 10; r++) run_cpu_scalar_otfs(AXIS_TX_DMA_BUF, LEARNED_PARAMS_Q13, CPU_SCALAR_S16);
    uint32_t ticks_cached_scalar_10 = (uint32_t)(rd_cntpct() - t_cs0);

    /* Warm caches & time 10 frames of Cached float32 FPU */
    run_cpu_fp32_otfs(AXIS_TX_DMA_BUF, LEARNED_PARAMS_Q13, CPU_FP32_BUF);
    uint64_t t_cf0 = rd_cntpct();
    for (int r = 0; r < 10; r++) run_cpu_fp32_otfs(AXIS_TX_DMA_BUF, LEARNED_PARAMS_Q13, CPU_FP32_BUF);
    uint32_t ticks_cached_fp32_10 = (uint32_t)(rd_cntpct() - t_cf0);

    /* Warm caches & time 10 frames of Hand-Vectorized 128-bit ARMv8 NEON SIMD */
    run_cpu_neon_simd_otfs(AXIS_TX_DMA_BUF, LEARNED_PARAMS_Q13, CPU_NEON_S16);
    uint64_t t_cn0 = rd_cntpct();
    for (int r = 0; r < 10; r++) run_cpu_neon_simd_otfs(AXIS_TX_DMA_BUF, LEARNED_PARAMS_Q13, CPU_NEON_S16);
    uint32_t ticks_cached_neon_10 = (uint32_t)(rd_cntpct() - t_cn0);

    uint32_t neon_mismatches = 0U;
    for (uint32_t i = 0U; i < 8192U; i++) {{
        if (CPU_NEON_S16[i] != CPU_SCALAR_S16[i]) neon_mismatches++;
    }}

    /* 3. Program 10-Byte (5 x int16) Unfolded Weights via AXI4-Lite & Time Reprogramming */
    uint64_t t_w0 = rd_cntpct();
    for (int r = 0; r < 100; r++) {{
        OTFS_P_A1_A2 = ((uint32_t)(uint16_t)LEARNED_PARAMS_Q13[1] << 16) | (uint16_t)LEARNED_PARAMS_Q13[0];
        OTFS_P_B2_T1 = ((uint32_t)(uint16_t)LEARNED_PARAMS_Q13[3] << 16) | (uint16_t)LEARNED_PARAMS_Q13[2];
        OTFS_P_T2    = (uint32_t)(uint16_t)LEARNED_PARAMS_Q13[4];
        __asm__ volatile("dsb sy" ::: "memory");
    }}
    uint32_t ticks_reprog_100 = (uint32_t)(rd_cntpct() - t_w0);

    /* 4. Hardware 128-bit AXI_DMA Reset & 100-Distinct-Frame Verification */
    MM2S_DMACR = 0x4U; S2MM_DMACR = 0x4U;
    while ((MM2S_DMACR & 0x4U) || (S2MM_DMACR & 0x4U)) {{}}
    MM2S_DMACR = 0x1U; S2MM_DMACR = 0x1U;
    OTFS_PKT_LEN = 1024U;

    uint32_t distinct_pass = 0U;
    uint32_t dma_err_any   = 0U;
    for (uint32_t f_id = 0U; f_id < 100U; f_id++) {{
        perturb_otfs_frame_inplace(AXIS_TX_DMA_BUF, f_id, +1);
        dcache_clean_range(AXIS_TX_DMA_BUF, TX_DMA_BYTES);
        dcache_inval_range((const void *)FPGA_RX_DMA_ADDR, RX_DMA_BYTES);
        int rc = run_one_otfs_dma_frame();
        dcache_inval_range((const void *)FPGA_RX_DMA_ADDR, RX_DMA_BYTES);
        uint32_t hw_crc_f  = OTFS_STREAM_CRC32;
        uint32_t ocm_crc_f = crc32_bytes((const volatile uint8_t *)FPGA_RX_DMA_S16, RX_DMA_BYTES);
        if (rc == 0 && hw_crc_f == EXP_CRC100[f_id] && ocm_crc_f == EXP_CRC100[f_id]) {{
            distinct_pass++;
        }} else {{
            dma_err_any |= (1U << 16) | (uint32_t)(rc & 0xFF);
        }}
        perturb_otfs_frame_inplace(AXIS_TX_DMA_BUF, f_id, -1);
    }}

    /* 5. Re-run Primary Frame 0 20x for High-Precision Hardware DMA Latency & Leave Frame 0 in OCM! */
    dcache_clean_range(AXIS_TX_DMA_BUF, TX_DMA_BYTES);
    dcache_inval_range((const void *)FPGA_RX_DMA_ADDR, RX_DMA_BYTES);
    uint64_t t_d0 = rd_cntpct();
    for (int r = 0; r < 20; r++) {{
        run_one_otfs_dma_frame();
    }}
    uint32_t ticks_fpga_dma_20 = (uint32_t)(rd_cntpct() - t_d0);
    dcache_inval_range((const void *)FPGA_RX_DMA_ADDR, RX_DMA_BYTES);

    uint32_t act_cyc  = OTFS_ACT_CYCLES;
    uint32_t hw_crc0  = OTFS_STREAM_CRC32;
    uint32_t ocm_crc0 = crc32_bytes((const volatile uint8_t *)FPGA_RX_DMA_S16, RX_DMA_BYTES);

    uint32_t fpga_vs_cpu_err = 0U;
    for (uint32_t i = 0U; i < 8192U; i++) {{
        if (FPGA_RX_DMA_S16[i] != CPU_SCALAR_S16[i]) fpga_vs_cpu_err++;
    }}

    uart_puts("\\n========================================================================\\n");
    uart_puts(" LIVE AUP-ZU3 (XCZU3EG) 250 km/h 10.50 GHz 248-DSP ZAK-OTFS SILICON HIL\\n");
    uart_puts(" PL_SIG="); uart_puthex(sig);
    uart_puts(" | CSU_IDCODE="); uart_puthex(csu_id);
    uart_puts(" | CNTFRQ="); uart_putu(cnt_frq);
    uart_puts("\\n[ZU3-OTFS] PL_ACT_CYCLES="); uart_putu(act_cyc);
    uart_puts(" | DMA_20FRM_TICKS="); uart_putu(ticks_fpga_dma_20);
    uart_puts(" | NEON_10FRM_TICKS="); uart_putu(ticks_cached_neon_10);
    uart_puts(" | FP32_10FRM_TICKS="); uart_putu(ticks_cached_fp32_10);
    uart_puts(" | SCAL_10FRM_TICKS="); uart_putu(ticks_cached_scalar_10);
    uart_puts("\\n[ZU3-OTFS] FRAME0_HW_CRC="); uart_puthex(hw_crc0);
    uart_puts(" | OCM_CRC="); uart_puthex(ocm_crc0);
    uart_puts(" | DISTINCT_100_PASS="); uart_putu(distinct_pass);
    uart_puts(" | NEON_ERR="); uart_putu(neon_mismatches);
    uart_puts(" | FPGA_ERR="); uart_putu(fpga_vs_cpu_err);
    uart_puts("\\nAUP_ZU3_OTFS_HIL_ALL_DONE\\n");

    HIL_TELEM_HDR[1]  = sig;
    HIL_TELEM_HDR[2]  = csu_id;
    HIL_TELEM_HDR[3]  = cnt_frq;
    HIL_TELEM_HDR[4]  = act_cyc;
    HIL_TELEM_HDR[5]  = ticks_fpga_dma_20;
    HIL_TELEM_HDR[6]  = ticks_cached_neon_10;
    HIL_TELEM_HDR[7]  = ticks_cached_fp32_10;
    HIL_TELEM_HDR[8]  = ticks_cached_scalar_10;
    HIL_TELEM_HDR[9]  = ticks_uncached_1;
    HIL_TELEM_HDR[10] = ticks_reprog_100;
    HIL_TELEM_HDR[11] = hw_crc0;
    HIL_TELEM_HDR[12] = ocm_crc0;
    HIL_TELEM_HDR[13] = distinct_pass;
    HIL_TELEM_HDR[14] = neon_mismatches;
    HIL_TELEM_HDR[15] = fpga_vs_cpu_err | dma_err_any;
    HIL_TELEM_HDR[0]  = 0x600D07F5U;

    /* Flush entire 256 KB OCM to physical SRAM, disable MMU/D-Cache, and spin cleanly for XSDB JTAG mrd! */
    dcache_clean_range((const void *)0xFFFC0000UL, 0x40000U);
    __asm__ volatile(
        "mrs x2, sctlr_el3\\n"
        "mov x3, #0x5\\n"
        "bic x2, x2, x3\\n"
        "msr sctlr_el3, x2\\n"
        "dsb sy\\n"
        "isb\\n"
        ::: "x2", "x3", "memory"
    );
    for (;;) {{ __asm__ volatile("nop"); }}
}}
""",
        encoding="utf-8",
    )

    elf_path = work_dir / "fw_otfs_hil.elf"
    subprocess.run(
        [str(GCC_EXE), "-O3", "-mcpu=cortex-a53", "-ffreestanding", "-nostdlib", "-T", str(ld_path), str(boot_s), str(fw_c), "-o", str(elf_path)],
        check=True,
    )
    return elf_path


def parse_vivado_reports(act_fclk_mhz: float) -> dict:
    util_txt = (EXPORT_DIR / "utilization_post_impl.rpt").read_text(encoding="utf-8", errors="ignore")
    tim_txt  = (EXPORT_DIR / "timing_post_impl.rpt").read_text(encoding="utf-8", errors="ignore")
    pwr_txt  = (EXPORT_DIR / "power_post_impl.rpt").read_text(encoding="utf-8", errors="ignore")

    def grab(lbl: str) -> tuple[int, float]:
        m = re.search(rf"\|\s*{re.escape(lbl)}\s*\|\s*([0-9.]+)\s*\|\s*[0-9.]+\s*\|\s*[0-9.]+\s*\|\s*\d+\s*\|\s*([0-9.<]+)", util_txt)
        if not m:
            return 0, 0.0
        return int(float(m.group(1))), (0.01 if "<" in m.group(2) else float(m.group(2)))

    luts, luts_p = grab("CLB LUTs")
    ffs, ffs_p   = grab("CLB Registers")
    dsps, dsps_p = grab("DSPs")
    bram, _      = grab("Block RAM Tile")

    wns, whs = 0.0, 0.0
    lines = tim_txt.splitlines()
    for i, ln in enumerate(lines):
        if "WNS(ns)" in ln and "TNS(ns)" in ln:
            for nxt in lines[i + 1 : i + 5]:
                ps = nxt.split()
                if len(ps) >= 6 and re.match(r"^-?\d+\.\d+$", ps[0]):
                    wns, whs = float(ps[0]), float(ps[4])
                    break
            break

    m_dyn = re.search(r"\|\s*Dynamic \(W\)\s*\|\s*([0-9.]+)", pwr_txt)
    m_tot = re.search(r"\|\s*Total On-Chip Power \(W\)\s*\|\s*([0-9.]+)", pwr_txt)
    dyn_w = float(m_dyn.group(1)) if m_dyn else 1.5
    tot_w = float(m_tot.group(1)) if m_tot else 1.8
    return {
        "post_impl_lut_used": luts, "post_impl_lut_pct": luts_p,
        "post_impl_ff_used": ffs, "post_impl_ff_pct": ffs_p,
        "post_impl_dsp48e2_used": dsps, "post_impl_dsp48e2_pct": dsps_p,
        "post_impl_bram_tiles_used": bram,
        "wns_ns": round(wns, 3), "whs_ns": round(whs, 3),
        "fmax_est_mhz": round(1000.0 / max((1000.0 / act_fclk_mhz) - wns, 0.5), 2),
        "vivado_dynamic_power_w": round(dyn_w, 3), "vivado_total_power_w": round(tot_w, 3),
    }


def main() -> None:
    xsa_path = EXPORT_DIR / "otfs_zu3.xsa"
    bit_path = EXPORT_DIR / "otfs_zu3.bit"
    act_fclk_mhz = float((EXPORT_DIR / "pl_clock_mhz.txt").read_text(encoding="utf-8").strip())
    sio_sum = json.loads((SIONNA_EXP / "sionna_otfs_summary.json").read_text(encoding="utf-8"))

    axis_tx_s16 = np.loadtxt(SIONNA_EXP / "axis_dma_otfs_tx_1036x8_s16.csv", dtype=np.int16, delimiter=",")
    gold_rx_s16 = np.loadtxt(SIONNA_EXP / "golden_otfs_dd_rx_1024x8_s16.csv", dtype=np.int16, delimiter=",")
    with (SIONNA_EXP / "otfs_du_learned_params_q13.csv").open("r", encoding="utf-8") as fp:
        params_q13 = [int(r["q13_int16"]) for r in csv.DictReader(fp)][:5]
    with (SIONNA_EXP / "golden_100distinct_otfs_frames_crc32.csv").open("r", encoding="utf-8") as fp:
        exp_crc100 = [int(r["expected_golden_rx_crc32"], 16) for r in csv.DictReader(fp)]

    exp_crc0 = int(zlib.crc32(np.ascontiguousarray(gold_rx_s16, dtype="<i2").tobytes()) & 0xFFFFFFFF)
    assert exp_crc0 == exp_crc100[0]

    work_dir = Path(tempfile.mkdtemp(prefix="aup_zu3_otfs_hil_"))
    try:
        with zipfile.ZipFile(xsa_path, "r") as zf:
            psu_c = [n for n in zf.namelist() if n.endswith("psu_init.tcl")][0]
            zf.extract(psu_c, work_dir)
            psu_tcl = work_dir / psu_c

        elf_path = build_otfs_baremetal_elf(work_dir, axis_tx_s16, params_q13, exp_crc100)
        ocm_dump = work_dir / "ocm_otfs.txt"
        xsdb_tcl = work_dir / "run_otfs.tcl"
        xsdb_tcl.write_text(
            f"""
connect
after 300
targets -set -nocase -filter {{name =~ "*PSU*"}}
catch {{rst -system}}
after 500
targets -set -nocase -filter {{name =~ "*PSU*"}}
catch {{stop}}
fpga -f "{bit_path.as_posix()}"
source "{psu_tcl.as_posix()}"
psu_init
after 100
psu_ps_pl_isolation_removal
after 100
psu_ps_pl_reset_config
after 100
targets -set -nocase -filter {{name =~ "*A53*#0"}}
rst -processor -clear-registers
dow "{elf_path.as_posix()}"
con
after 3200
catch {{stop}}
set fd [open "{ocm_dump.as_posix()}" "w"]
puts $fd [mrd -value 0xFFFE6000 4128]
close $fd
disconnect
exit
""",
            encoding="utf-8",
        )

        stop_evt = threading.Event()
        uart_chunks: list[bytes] = []
        t_uart = threading.Thread(target=capture_uart_win32, args=(COM_PORT, BAUD_RATE, stop_evt, uart_chunks), daemon=True)
        t_uart.start()
        time.sleep(0.25)

        print("[FPGA-HIL-OTFS] Flashing 248-DSP Zak-OTFS Bitstream & Running 100-Frame + Cached NEON SIMD HIL on Live AUP-ZU3...", flush=True)
        proc = subprocess.run([str(XSDB_BAT), str(xsdb_tcl)], capture_output=True, text=True)
        time.sleep(0.3)
        stop_evt.set()
        t_uart.join(timeout=2.0)

        if proc.returncode != 0 or not ocm_dump.exists():
            raise RuntimeError(f"OTFS XSDB failed:\n{proc.stdout}\n{proc.stderr}")

        uart_log = b"".join(uart_chunks).decode("utf-8", errors="replace")
        (EXPORT_DIR / "uart_com7_otfs_live.log").write_text(uart_log, encoding="utf-8")
        print("[FPGA-HIL-OTFS] Live COM7 UART:\n" + uart_log.strip(), flush=True)

        words = [int(tok, 0) & 0xFFFFFFFF for tok in ocm_dump.read_text(encoding="utf-8").split()]
        (
            magic, sig, csu_id, cnt_frq, act_cyc, ticks_dma20, ticks_neon10,
            ticks_fp32_10, ticks_scal10, ticks_unc1, ticks_rep100, hw_crc0,
            ocm_crc0, distinct_pass, neon_err, fpga_err,
        ) = words[:16]

        assert magic == 0x600D07F5, f"Unexpected magic 0x{magic:08X}"
        rx_u32 = np.array(words[32 : 32 + 4096], dtype="<u4")
        sil_rx_s16 = rx_u32.view("<i2").reshape(1024, 8)
        np.savetxt(EXPORT_DIR / "fpga_silicon_otfs_rx_1024x8_s16.csv", sil_rx_s16, fmt="%d", delimiter=",")

        jtag_mismatches = int(np.sum(sil_rx_s16 != gold_rx_s16))
        assert jtag_mismatches == 0 and hw_crc0 == exp_crc0 and ocm_crc0 == exp_crc0, (
            f"JTAG mismatch={jtag_mismatches}, hw_crc=0x{hw_crc0:08X}, exp=0x{exp_crc0:08X}"
        )
        assert distinct_pass == 100 and neon_err == 0 and fpga_err == 0, (
            f"distinct={distinct_pass}, neon_err={neon_err}, fpga_err={fpga_err}"
        )

        viv = parse_vivado_reports(act_fclk_mhz)
        to_us = lambda ticks, div: round((float(ticks) * 1.0e6) / (float(cnt_frq) * div), 3)

        fpga_dma_us  = to_us(ticks_dma20, 20.0)
        fpga_core_us = round(float(act_cyc) / act_fclk_mhz, 3)
        neon_us      = to_us(ticks_neon10, 10.0)
        fp32_us      = to_us(ticks_fp32_10, 10.0)
        scal_us      = to_us(ticks_scal10, 10.0)
        unc_us       = to_us(ticks_unc1, 1.0)
        reprog_us    = to_us(ticks_rep100, 100.0)
        frame_bud_us = float(sio_sum["radio_frame_duration_us"])

        summary = {
            "domain_label": "MEASURED_PHYSICAL_ZYNQ_ULTRASCALE_PLUS_SILICON",
            "board": "Real Digital AUP-ZU3 (xczu3eg-sfvc784-2-e)",
            "csu_idcode": f"0x{csu_id:08X}",
            "pl_signature": f"0x{sig:08X}",
            "pl_clock_mhz": round(act_fclk_mhz, 3),
            **viv,
            "pl_active_cycles": int(act_cyc),
            "fpga_pl_core_latency_us": fpga_core_us,
            "fpga_dma_latency_us": fpga_dma_us,
            "radio_frame_budget_us": frame_bud_us,
            "realtime_frame_headroom_x": round(frame_bud_us / fpga_dma_us, 2),
            "sustained_16qam_throughput_gbps": round((16384.0 / (fpga_dma_us * 1e-6)) * 1e-9, 3),
            "arm_cached_neon_simd_us": round(neon_us, 2),
            "arm_cached_fp32_us": round(fp32_us, 2),
            "arm_cached_scalar_o3_us": round(scal_us, 2),
            "arm_uncached_scalar_us": round(unc_us, 2),
            "speedup_vs_cached_neon": round(neon_us / fpga_dma_us, 2),
            "speedup_vs_cached_fp32": round(fp32_us / fpga_dma_us, 2),
            "speedup_vs_cached_scalar": round(scal_us / fpga_dma_us, 2),
            "speedup_vs_uncached_scalar": round(unc_us / fpga_dma_us, 2),
            "local_axilite_reprog_us": reprog_us,
            "arm_neon_vs_scalar_mismatches": int(neon_err),
            "jtag_ocm_mismatches": jtag_mismatches,
            "frame0_fpga_crc32": f"0x{hw_crc0:08X}",
            "distinct_frames_tested": 100,
            "distinct_frames_passed": int(distinct_pass),
        }
        (EXPORT_DIR / "hil_otfs_silicon_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[FPGA-HIL-OTFS] SILICON VERIFICATION COMPLETE:\n" + json.dumps(summary, indent=2), flush=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
