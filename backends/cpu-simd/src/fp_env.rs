//! Check the current thread before using round-to-nearest SIMD shortcuts.

#[inline]
pub(crate) fn default_mode() -> bool {
    let mut csr = 0u32;
    // SAFETY: STMXCSR stores the current thread's 32-bit SIMD control
    // word in a writable u32. It does not change the floating-point state.
    unsafe {
        std::arch::asm!("stmxcsr [{ptr}]", ptr = in(reg) &mut csr, options(nostack, preserves_flags));
    }
    default_rounding(csr)
}

fn default_rounding(csr: u32) -> bool {
    // Require round-to-nearest, masked exceptions, and no DAZ or FTZ.
    // Ignore sticky flags raised by preceding arithmetic.
    csr & 0xffc0 == 0x1f80
}

#[test]
fn sticky_flags_do_not_change_the_control_mode() {
    assert!(default_rounding(0x1fbf));
    for bit in 6..16 {
        assert!(!default_rounding(0x1f80 ^ (1 << bit)));
    }
}
