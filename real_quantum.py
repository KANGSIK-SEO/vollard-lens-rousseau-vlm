from __future__ import annotations

import os
import io
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from PIL import Image


ROOT = Path(__file__).resolve().parent
DESKTOP_ENV = Path.home() / "Desktop" / ".env"
REAL_REFERENCE = ROOT.parent / "art_authenticator" / "data" / "authentic_distribution.npy"
BACKEND_NAME = "ibm_marrakesh"
N_QUBITS = 4
SHOTS = 512
_ACTIVE_JOB = None
ROUSSEAU_MANIFEST = ROOT / "data" / "rousseau_manifest.json"


def image_angles(image: Image.Image) -> np.ndarray:
    arr = np.asarray(image.convert("L").resize((16, 16)), dtype=np.float32) / 255
    return arr.reshape(4, 4, 4, 4).mean(axis=(1, 3)).ravel()[:N_QUBITS] * np.pi


def build_circuit(angles: np.ndarray, measure: bool = True):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(N_QUBITS)
    for index, angle in enumerate(angles):
        qc.ry(float(angle), index)
    for index in range(N_QUBITS - 1):
        qc.cx(index, index + 1)
    for index, angle in enumerate(angles):
        qc.ry(float(angle) * .5, index)
    if measure:
        qc.measure_all()
    return qc


def expectations(counts: dict[str, int]) -> np.ndarray:
    total = max(sum(counts.values()), 1)
    values = np.zeros(N_QUBITS, dtype=np.float64)
    for bitstring, count in counts.items():
        bits = list(reversed(bitstring.replace(" ", "")))[:N_QUBITS]
        for index, bit in enumerate(bits):
            values[index] += (1 if bit == "0" else -1) * count
    return values / total


def ideal_expectations(image: Image.Image) -> np.ndarray:
    """Qiskit Statevector reference for the same feature-map circuit, without QPU noise."""
    from qiskit.quantum_info import SparsePauliOp, Statevector
    state = Statevector.from_instruction(build_circuit(image_angles(image), measure=False))
    values = []
    for qubit in range(N_QUBITS):
        label = ["I"] * N_QUBITS
        label[N_QUBITS - 1 - qubit] = "Z"
        values.append(float(np.real(state.expectation_value(SparsePauliOp("".join(label))))))
    return np.asarray(values)


def rousseau_quantum_neighbors(vector: np.ndarray) -> list[dict]:
    if not ROUSSEAU_MANIFEST.exists():
        return []
    records = json.loads(ROUSSEAU_MANIFEST.read_text(encoding="utf-8"))
    ranked = []
    for item in records:
        path = ROOT / "data" / item["image"]
        if not path.exists():
            continue
        reference = ideal_expectations(Image.open(path).convert("RGB"))
        distance = float(np.linalg.norm(vector - reference))
        similarity = float(np.clip(1.0 - distance / 4.0, 0, 1) * 100)
        ranked.append({"title":item["title"], "source":item["source"],
                       "distance":round(distance,4), "similarity":round(similarity,1),
                       "ideal_pauli_z":[round(float(x),4) for x in reference]})
    return sorted(ranked, key=lambda row: row["distance"])[:5]


def _cancel(job) -> None:
    try:
        job.cancel()
    except Exception:
        pass


def _term_handler(signum, frame):
    if _ACTIVE_JOB is not None:
        _cancel(_ACTIVE_JOB)
    raise SystemExit(124)


def _run_impl(image: Image.Image, timeout_seconds: float) -> dict:
    """Child-process QPU implementation. Parent enforces the hard deadline."""
    global _ACTIVE_JOB
    signal.signal(signal.SIGTERM, _term_handler)
    started = time.monotonic()
    job = None
    try:
        load_dotenv(DESKTOP_ENV, override=False)
        token = os.getenv("IBM_QUANTUM_API_KEY", "").strip()
        instance = os.getenv("IBM_QUANTUM_CRN", "").strip()
        if not token:
            return {"status":"error", "error":"IBM Quantum API 키가 없습니다.", "hardware_used":False}
        if not REAL_REFERENCE.exists():
            return {"status":"error", "error":"실제 하드웨어 진품 기준 분포가 없습니다.", "hardware_used":False}

        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

        service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token, instance=instance or None)
        backend = service.backend(BACKEND_NAME)
        circuit = build_circuit(image_angles(image))
        transpiled = generate_preset_pass_manager(backend=backend, optimization_level=1).run(circuit)
        if time.monotonic() - started >= timeout_seconds:
            return {"status":"timeout", "error":"양자 분석 준비 시간이 30초를 초과했습니다.", "hardware_used":False}

        job = SamplerV2(mode=backend).run([transpiled], shots=SHOTS)
        _ACTIVE_JOB = job
        job_id = job.job_id()
        while True:
            elapsed = time.monotonic() - started
            if elapsed >= timeout_seconds:
                _cancel(job)
                return {"status":"timeout", "error":"IBM QPU 작업이 30초 안에 완료되지 않아 취소했습니다.",
                        "hardware_used":False, "job_id":job_id, "elapsed":round(elapsed,2)}
            status = str(job.status()).upper()
            if status == "DONE":
                break
            if status in {"ERROR", "FAILED", "CANCELLED"}:
                return {"status":"error", "error":f"IBM QPU 작업 상태: {status}",
                        "hardware_used":False, "job_id":job_id}
            time.sleep(min(1.0, max(timeout_seconds - elapsed, .1)))

        remaining = max(timeout_seconds - (time.monotonic() - started), .1)
        result = job.result(timeout=remaining)
        counts = result[0].data.meas.get_counts()
        vector = expectations(counts)
        total = max(sum(counts.values()), 1)
        probabilities = np.asarray([count / total for count in counts.values()], dtype=float)
        entropy = float(-(probabilities * np.log2(np.maximum(probabilities, 1e-12))).sum())
        normalized_entropy = entropy / N_QUBITS
        standard_errors = np.sqrt(np.maximum(1.0 - vector ** 2, 0.0) / total)
        top_states = sorted(counts.items(), key=lambda pair: pair[1], reverse=True)[:8]
        operation_counts = {str(name):int(value) for name,value in transpiled.count_ops().items()}
        reference = np.load(REAL_REFERENCE)
        mean = reference.mean(axis=0)
        covariance = np.cov(reference, rowvar=False) + np.eye(N_QUBITS) * 1e-3
        delta = vector - mean
        distance = float(np.sqrt(delta @ np.linalg.pinv(covariance) @ delta))
        risk = float(np.clip((distance - 1.0) / 3.5 * 100, 0, 100))
        return {"status":"completed", "hardware_used":True, "backend":BACKEND_NAME,
                "job_id":job_id, "elapsed":round(time.monotonic()-started,2),
                "mahalanobis":round(distance,3), "risk":round(risk,1),
                "expectations":[round(float(x),4) for x in vector],
                "expectation_standard_errors":[round(float(x),4) for x in standard_errors],
                "image_feature_angles_rad":[round(float(x),4) for x in image_angles(image)],
                "shots":total, "logical_qubits":N_QUBITS,
                "circuit_depth":int(transpiled.depth()), "circuit_operations":operation_counts,
                "unique_states":len(counts), "shannon_entropy_bits":round(entropy,4),
                "normalized_entropy":round(normalized_entropy,4),
                "top_measurement_states":[{"state":state,"counts":int(count),
                                           "probability":round(count/total,4)} for state,count in top_states],
                "rousseau_quantum_neighbors":rousseau_quantum_neighbors(vector)}
    except Exception as exc:
        if job is not None:
            _cancel(job)
        elapsed = time.monotonic() - started
        status = "timeout" if elapsed >= timeout_seconds else "error"
        return {"status":status, "hardware_used":False,
                "error":f"{type(exc).__name__}: {exc}", "elapsed":round(elapsed,2)}


def run_real_hardware(image: Image.Image, timeout_seconds: float = 30.0) -> dict:
    """Run an independent IBM-QPU worker with a hard wall-clock timeout."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=90)
    worker = ROOT / "quantum_worker.py"
    started = time.monotonic()
    process = subprocess.Popen(
        [sys.executable, str(worker), str(timeout_seconds)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        stdout, stderr = process.communicate(input=buffer.getvalue(), timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        process.terminate()  # worker SIGTERM handler attempts remote-job cancellation
        try:
            process.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
        return {"status":"timeout", "hardware_used":False,
                "error":"IBM Quantum 전체 분석 시간이 30초를 초과해 강제 종료했습니다.",
                "elapsed":round(time.monotonic()-started,2)}
    if process.returncode != 0:
        detail = stderr.decode("utf-8", errors="replace").strip().splitlines()[-1:] or ["알 수 없는 오류"]
        return {"status":"error", "hardware_used":False,
                "error":f"양자 작업자 오류: {detail[0]}",
                "elapsed":round(time.monotonic()-started,2)}
    try:
        return json.loads(stdout.decode("utf-8"))
    except Exception:
        return {"status":"error", "hardware_used":False,
                "error":"양자 작업자의 결과 형식이 올바르지 않습니다.",
                "elapsed":round(time.monotonic()-started,2)}
