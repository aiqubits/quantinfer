use std::process::Command;

#[test]
fn synthetic_conformance_cannot_be_mistaken_for_real_model_acceptance() {
    for command in ["conformance", "conformance-synthetic"] {
        let output = Command::new(env!("CARGO_BIN_EXE_quantinfer-xtask"))
            .arg(command)
            .output()
            .unwrap();
        assert!(output.status.success(), "{command}: {output:?}");
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(stdout
            .lines()
            .any(|line| line == "conformance_scope=synthetic"));
        assert!(stdout
            .lines()
            .any(|line| line == "real_model_acceptance=not_executed"));
        // Existing consumers can still read the successful synthetic result.
        assert!(stdout
            .lines()
            .any(|line| line.starts_with("conformance_ok ")));
    }
}

#[test]
fn help_identifies_synthetic_commands_and_real_model_entry() {
    let output = Command::new(env!("CARGO_BIN_EXE_quantinfer-xtask"))
        .arg("--help")
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("conformance-synthetic"));
    assert!(stdout.contains("synthetic fixtures only"));
    assert!(stdout.contains("model-conformance.yml"));
}
