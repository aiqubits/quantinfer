//! Optional process CPU/fault observations around existing generation phases.
//! Linux stat uses process (all-thread) counters, excluding waited-for children.
//! The ordinary profile and acceptance commands do not enable this observer.
use serde_json::{json, Value};
use std::time::Instant;

#[derive(Debug, Clone, PartialEq, Eq)]
struct Counters {
    pid: u64,
    started_ticks: u64,
    user_ticks: u64,
    system_ticks: u64,
    minor_faults: u64,
    major_faults: u64,
}

impl Counters {
    fn json(&self) -> Value {
        json!({"pid":self.pid,"started_ticks":self.started_ticks,
            "user_ticks":self.user_ticks,"system_ticks":self.system_ticks,
            "minor_page_faults":self.minor_faults,"major_page_faults":self.major_faults})
    }
}

fn parse_stat(text: &str) -> Result<Counters, String> {
    let (pid, rest) = text.split_once(" (").ok_or("stat has no command field")?;
    // comm can contain whitespace, newlines and closing parentheses.
    let end = rest
        .rfind(')')
        .ok_or("stat has no closing command delimiter")?;
    let fields: Vec<_> = rest[end + 1..].split_whitespace().collect();
    let number = |index: usize| -> Result<u64, String> {
        fields
            .get(index)
            .ok_or_else(|| format!("stat missing field {}", index + 3))?
            .parse()
            .map_err(|_| format!("stat invalid field {}", index + 3))
    };
    let counters = Counters {
        pid: pid.parse().map_err(|_| "stat invalid pid")?,
        started_ticks: number(19)?,
        user_ticks: number(11)?,
        system_ticks: number(12)?,
        minor_faults: number(7)?,
        major_faults: number(9)?,
    };
    if counters.pid == 0 || counters.started_ticks == 0 {
        return Err("stat missing process identity".into());
    }
    Ok(counters)
}

fn parse_tick_hz(bytes: &[u8]) -> Result<u64, String> {
    const WORD: usize = std::mem::size_of::<usize>();
    if !bytes.len().is_multiple_of(2 * WORD) {
        return Err("auxv has a truncated entry".into());
    }
    let mut frequency = None;
    for pair in bytes.as_chunks::<{ 2 * WORD }>().0 {
        let key = usize::from_ne_bytes(pair[..WORD].try_into().unwrap());
        let value = usize::from_ne_bytes(pair[WORD..].try_into().unwrap());
        if key == 0 {
            break;
        }
        // Linux AT_CLKTCK, also documented in linux/auxvec.h.
        if key == 17 {
            if frequency.is_some() || value == 0 {
                return Err("auxv has an invalid/duplicate AT_CLKTCK".into());
            }
            frequency = Some(value as u64);
        }
    }
    frequency.ok_or_else(|| "auxv has no AT_CLKTCK".into())
}

fn sample() -> Result<Counters, String> {
    if !cfg!(target_os = "linux") {
        return Err("process phase counters require Linux procfs".into());
    }
    let text = std::fs::read_to_string("/proc/self/stat").map_err(|e| e.to_string())?;
    parse_stat(&text)
}

fn tick_hz() -> Result<u64, String> {
    if !cfg!(target_os = "linux") {
        return Err("clock tick frequency requires Linux auxv".into());
    }
    let bytes = std::fs::read("/proc/self/auxv").map_err(|e| e.to_string())?;
    parse_tick_hz(&bytes)
}

fn snapshot(value: &Result<Counters, String>) -> Value {
    match value {
        Ok(counters) => json!({"status":"observed","counters":counters.json()}),
        Err(error) => json!({"status":"unavailable","reason":error}),
    }
}

fn delta(before: &Counters, after: &Counters, hz: Option<u64>) -> Result<Value, String> {
    if before.pid != after.pid || before.started_ticks != after.started_ticks {
        return Err("process identity changed".into());
    }
    let subtract = |a: u64, b: u64| b.checked_sub(a).ok_or("process counter decreased");
    let user = subtract(before.user_ticks, after.user_ticks)?;
    let system = subtract(before.system_ticks, after.system_ticks)?;
    let minor = subtract(before.minor_faults, after.minor_faults)?;
    let major = subtract(before.major_faults, after.major_faults)?;
    let seconds = hz
        .filter(|n| *n > 0)
        .map(|hz| (user as f64 + system as f64) / hz as f64);
    Ok(
        json!({"status":"observed","user_ticks":user,"system_ticks":system,
        "cpu_seconds":seconds,"minor_page_faults":minor,"major_page_faults":major}),
    )
}

pub(super) struct Span {
    started: Instant,
    before: Result<Counters, String>,
}

pub(super) struct PhaseResources {
    hz: Result<u64, String>,
    records: Vec<Value>,
}

impl PhaseResources {
    pub(super) fn new() -> Self {
        Self {
            hz: tick_hz(),
            records: Vec::new(),
        }
    }

    pub(super) fn begin(&self) -> Span {
        Span {
            started: Instant::now(),
            before: sample(),
        }
    }

    pub(super) fn end(&mut self, phase: &str, span: Span) {
        let wall_seconds = span.started.elapsed().as_secs_f64();
        let after = sample();
        let counters = match (&span.before, &after) {
            (Ok(a), Ok(b)) => delta(a, b, self.hz.as_ref().ok().copied()),
            _ => Err("one or both process snapshots unavailable".into()),
        }
        .unwrap_or_else(|reason| json!({"status":"unavailable","reason":reason}));
        self.records
            .push(json!({"phase":phase,"wall_seconds":wall_seconds,
            "before":snapshot(&span.before),"after":snapshot(&after),"delta":counters}));
    }

    pub(super) fn report(self) -> Value {
        let frequency = match self.hz {
            Ok(hz) => json!({"status":"observed","value":hz}),
            Err(reason) => json!({"status":"unavailable","reason":reason}),
        };
        json!({"schema_version":1,"source":"/proc/self/stat",
            "clock_ticks_per_second":frequency,"phases":self.records,
            "scope":"Process-wide all-thread CPU/fault counters; excludes waited-for children. Windows enclose existing wall timers and include observation overhead. decode_loop includes token selection and the final forward, unlike profile_decode_ms. Tick resolution may yield zero for short phases. Not per-kernel cycles, instructions, frequency, cgroup quotas or root-cause proof."})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn stat() -> String {
        let mut fields = vec!["0".to_owned(); 24];
        fields[0] = "R".into();
        for (i, value) in [
            (7, 10),
            (8, 900),
            (9, 2),
            (10, 800),
            (11, 30),
            (12, 7),
            (13, 700),
            (14, 600),
            (19, 42),
        ] {
            fields[i] = value.to_string();
        }
        format!("123 (name ) with\nspace) {}", fields.join(" "))
    }

    #[test]
    fn handles_command_delimiters_and_excludes_child_counters() {
        let before = parse_stat(&stat()).unwrap();
        assert_eq!(
            (
                before.user_ticks,
                before.system_ticks,
                before.minor_faults,
                before.major_faults
            ),
            (30, 7, 10, 2)
        );
        let mut after = before.clone();
        after.user_ticks += 10;
        after.system_ticks += 2;
        after.minor_faults += 4;
        after.major_faults += 1;
        let value = delta(&before, &after, Some(100)).unwrap();
        assert_eq!(value["cpu_seconds"], 0.12);
        assert_eq!(value["minor_page_faults"], 4);
        assert_eq!(value["major_page_faults"], 1);
        assert!(delta(&before, &after, None).unwrap()["cpu_seconds"].is_null());
        assert!(parse_stat("123 (missing) R 0").is_err());
        assert!(parse_stat(&stat().replace(" 30 ", " -1 ")).is_err());
    }

    #[test]
    fn counter_resets_identity_changes_and_missing_data_are_explicit() {
        let before = parse_stat(&stat()).unwrap();
        for field in ["pid", "started", "user", "system", "minor", "major"] {
            let mut after = before.clone();
            match field {
                "pid" => after.pid += 1,
                "started" => after.started_ticks += 1,
                "user" => after.user_ticks = 0,
                "system" => after.system_ticks = 0,
                "minor" => after.minor_faults = 0,
                _ => after.major_faults = 0,
            }
            assert!(delta(&before, &after, Some(100)).is_err(), "{field}");
        }
        let missing = Err("procfs not mounted".into());
        assert_eq!(snapshot(&missing)["status"], "unavailable");
        let mut trace = PhaseResources {
            hz: Err("no auxv".into()),
            records: Vec::new(),
        };
        trace.end(
            "missing",
            Span {
                started: Instant::now(),
                before: missing,
            },
        );
        assert_eq!(trace.records[0]["delta"]["status"], "unavailable");
    }

    #[test]
    fn frequency_uses_native_auxv_entries_and_rejects_ambiguity() {
        fn aux(entries: &[(usize, usize)]) -> Vec<u8> {
            entries
                .iter()
                .flat_map(|(k, v)| [k.to_ne_bytes(), v.to_ne_bytes()].concat())
                .collect()
        }
        assert_eq!(
            parse_tick_hz(&aux(&[(3, 44), (17, 250), (0, 0)])).unwrap(),
            250
        );
        for bytes in [
            vec![1],
            aux(&[(0, 0)]),
            aux(&[(17, 0)]),
            aux(&[(17, 100), (17, 250)]),
        ] {
            assert!(parse_tick_hz(&bytes).is_err());
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn real_process_counts_worker_cpu_separately_from_sleep() {
        // A subprocess isolates these process counters from parallel Rust tests.
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "commands::phase_resources::tests::isolated_process_probe",
                "--ignored",
                "--nocapture",
            ])
            .env("QUANTINFER_PHASE_RESOURCE_PROBE", "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("running 1 test"));
        assert!(stdout.contains("test result: ok. 1 passed; 0 failed"));
    }

    #[test]
    #[cfg(target_os = "linux")]
    #[ignore = "executed in isolation by real_process_counts_worker_cpu_separately_from_sleep"]
    fn isolated_process_probe() {
        assert_eq!(
            std::env::var("QUANTINFER_PHASE_RESOURCE_PROBE").as_deref(),
            Ok("1")
        );
        let mut trace = PhaseResources::new();
        assert!(trace.hz.is_ok());
        let span = trace.begin();
        std::thread::spawn(|| {
            let read =
                || parse_stat(&std::fs::read_to_string("/proc/thread-self/stat").unwrap()).unwrap();
            let start = read();
            let deadline = Instant::now() + std::time::Duration::from_secs(10);
            loop {
                for i in 0..10000 {
                    std::hint::black_box(i * i);
                }
                let now = read();
                if now.user_ticks + now.system_ticks >= start.user_ticks + start.system_ticks + 6 {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "worker did not accumulate CPU ticks"
                );
            }
        })
        .join()
        .unwrap();
        trace.end("worker", span);
        let span = trace.begin();
        std::thread::sleep(std::time::Duration::from_millis(200));
        trace.end("sleep", span);
        let ticks = |r: &Value| {
            r["delta"]["user_ticks"].as_u64().unwrap()
                + r["delta"]["system_ticks"].as_u64().unwrap()
        };
        assert!(ticks(&trace.records[0]) >= 4);
        assert!(ticks(&trace.records[1]) <= 2);
        assert!(trace.records[1]["wall_seconds"].as_f64().unwrap() >= 0.19);
    }
}
