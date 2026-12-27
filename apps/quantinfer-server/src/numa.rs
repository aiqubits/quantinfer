//! Narrow the initial Linux thread's existing CPU set before spawning workers.
//! All service threads inherit it. No policy changes outside this process.
#[cfg(target_os = "linux")]
pub fn bind(node: usize) -> Result<(), String> {
    use rustix::thread::{sched_getaffinity, sched_setaffinity, CpuSet};
    let root = std::path::PathBuf::from(format!("/sys/devices/system/node/node{node}"));
    let allowed = sched_getaffinity(None).map_err(|e| format!("read CPU affinity: {e}"))?;
    let mut selected = CpuSet::new();
    for cpu in 0..CpuSet::MAX_CPU {
        if allowed.is_set(cpu) && root.join(format!("cpu{cpu}")).exists() {
            selected.set(cpu);
        }
    }
    if selected.count() == 0 {
        return Err(format!("NUMA node {node} has no CPUs in the allowed set"));
    }
    sched_setaffinity(None, &selected).map_err(|e| format!("bind NUMA node {node}: {e}"))?;
    eprintln!("NUMA node {node}, CPU affinity {selected:?}");
    Ok(())
}

#[cfg(not(target_os = "linux"))]
pub fn bind(_: usize) -> Result<(), String> {
    Err("--numa-node requires Linux".into())
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn numa_binding_preserves_the_allowed_mask() {
    use rustix::thread::{sched_getaffinity, CpuSet};
    std::thread::spawn(|| {
        let before = sched_getaffinity(None).unwrap();
        assert!(bind(usize::MAX).is_err());
        assert_eq!(before, sched_getaffinity(None).unwrap());
        if let Some(node) = (0..64).find(|&n| bind(n).is_ok()) {
            let after = sched_getaffinity(None).unwrap();
            assert!(after.count() > 0);
            for cpu in 0..CpuSet::MAX_CPU {
                if after.is_set(cpu) {
                    assert!(before.is_set(cpu));
                    assert!(std::path::Path::new(&format!(
                        "/sys/devices/system/node/node{node}/cpu{cpu}"
                    ))
                    .exists());
                }
            }
        }
    })
    .join()
    .unwrap();
}
