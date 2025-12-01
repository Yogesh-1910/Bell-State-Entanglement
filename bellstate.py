import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Statevector, DensityMatrix, partial_trace

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Bell State Entanglement Simulator",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- Simulation Helpers ----------------
def get_statevector(qc):
    """Simulates the circuit and returns the statevector as a qiskit Statevector or numpy array."""
    qc_copy = qc.copy()
    qc_copy.save_statevector()
    backend = AerSimulator()
    job = backend.run(qc_copy)
    result = job.result()
    # result.get_statevector requires the circuit reference in many qiskit versions
    try:
        sv = result.get_statevector(qc_copy)
    except Exception:
        # fallback to reading the saved data (some Aer versions)
        data = result.data(0)
        sv = data.get("statevector") or data.get("state_vector") or data.get("state")
        sv = np.array(sv, dtype=complex)
    # wrap in Statevector for convenience
    return Statevector(sv)

def get_measurement_counts(qc, shots=2048, is_noisy=False):
    """Return measurement counts. If is_noisy, introduce small flip-probability noise."""
    if is_noisy:
        ideal = get_measurement_counts(qc, shots, is_noisy=False)
        noisy = {}
        flip_p = 0.05
        for state, count in ideal.items():
            for _ in range(count):
                q1, q0 = int(state[0]), int(state[1])
                if np.random.rand() < flip_p: q0 = 1 - q0
                if np.random.rand() < flip_p: q1 = 1 - q1
                s = f"{q1}{q0}"
                noisy[s] = noisy.get(s, 0) + 1
        return noisy

    qc_copy = qc.copy()
    qc_copy.measure_all()
    backend = AerSimulator()
    job = backend.run(qc_copy, shots=shots)
    result = job.result()
    try:
        counts = result.get_counts(qc_copy)
    except Exception:
        counts = result.get_counts()
    return counts

def plot_probabilities(counts):
    st.subheader("Measurement Probabilities")
    total = sum(counts.values()) if counts else 0
    if total == 0:
        st.info("No measurements yet — press Measure to run shots.")
        return

    probs = {s: c / total for s, c in counts.items()}
    all_states = ["00", "01", "10", "11"]
    vals = [probs.get(s, 0) for s in all_states]

    fig, ax = plt.subplots()
    bars = ax.bar(all_states, vals)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Probability")
    ax.set_xlabel("Computational basis state")
    ax.set_title("Measurement Distribution")

    for b in bars:
        h = b.get_height()
        if h > 0:
            ax.text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom")

    st.pyplot(fig)

def display_statevector(sv: Statevector):
    st.subheader("Statevector (amplitudes)")
    # use qiskit's latex drawing
    try:
        st.latex(sv.draw(output="latex_source"))
    except Exception:
        # fallback display
        amps = np.round(np.array(sv.data), 6)
        lines = []
        for idx, amp in enumerate(amps):
            b = format(idx, "02b")
            lines.append(f"|{b}⟩ : {amp}")
        st.text("\n".join(lines))

# ---------------- Entanglement & Bell-ID ----------------
def is_entangled(statevector: Statevector, threshold=0.999) -> bool:
    """
    Returns True if the pure 2-qubit state is entangled.
    Uses reduced density matrix purity: Tr(rho_A^2) < threshold indicates mixed -> entangled.
    """
    dm = DensityMatrix(statevector)
    # partial trace over qubit 1 to get reduced density of qubit 0
    rho_A = partial_trace(dm, [1])
    rhoA_data = np.array(rho_A.data, dtype=complex)
    purity = np.real(np.trace(rhoA_data @ rhoA_data))
    return purity < threshold

def identify_bell_state(statevector: Statevector):
    """
    Computes fidelity with each of the 4 Bell states and returns the best match and fidelity.
    Returns (label, fidelity) where fidelity in [0,1].
    If fidelity < 0.85, returns (None, fidelity) to indicate no close match.
    """
    # define Bell states (ordering q1q0 in computational basis used earlier: index bitstring is q1q0)
    # but Statevector uses standard ordering where index bitstring corresponds to qubits [q0,q1]? To avoid confusion we build vectors explicitly:
    # We'll use the standard ordering |q0 q1> (q0 is leftmost), and indices as |00>,|01>,|10>,|11>.
    # Construct Bell vectors in that same ordering.
    norm = 1/np.sqrt(2)
    phi_plus = norm * np.array([1, 0, 0, 1], dtype=complex)   # |00> + |11>
    phi_minus = norm * np.array([1, 0, 0, -1], dtype=complex) # |00> - |11>
    psi_plus = norm * np.array([0, 1, 1, 0], dtype=complex)   # |01> + |10>
    psi_minus = norm * np.array([0, 1, -1, 0], dtype=complex) # |01> - |10>

    bell_map = {
        "Φ⁺": phi_plus,
        "Φ⁻": phi_minus,
        "Ψ⁺": psi_plus,
        "Ψ⁻": psi_minus
    }

    sv = np.array(statevector.data, dtype=complex)
    best_label = None
    best_fid = 0.0
    for label, vec in bell_map.items():
        # fidelity between pure states |a> and |b> is |<a|b>|^2
        fid = np.abs(np.vdot(vec, sv))**2
        if fid > best_fid:
            best_fid = fid
            best_label = label
    if best_fid < 0.85:
        return (None, float(best_fid))
    return (best_label, float(best_fid))

# ---------------- Initialize Session State ----------------
if "qc" not in st.session_state:
    st.session_state.qc = QuantumCircuit(2)
    st.session_state.history = ["Initialized circuit: |00⟩"]
    st.session_state.measured = False
    st.session_state.counts = {}

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Controls")
    is_noisy = st.checkbox("Enable noise (small measurement flips)", value=False)
    shots = st.number_input("Shots for measurement", min_value=256, max_value=10000, value=2048, step=256)
    st.markdown("---")
    if st.button("🔄 Reset simulator", use_container_width=True):
        st.session_state.qc = QuantumCircuit(2)
        st.session_state.history = ["Reset circuit: |00⟩"]
        st.session_state.measured = False
        st.session_state.counts = {}
        st.rerun()

# ---------------- Main UI ----------------
st.title("⚛️ Interactive Bell-State Entanglement Simulator — Step-by-step")
st.markdown(
    """
Build Bell states by adding gates step-by-step.

Typical sequences:
- Φ⁺ : H(q0) → CNOT(q0→q1)  
- Φ⁻ : H(q0) → CNOT(q0→q1) → Z(q0)  
- Ψ⁺ : H(q0) → CNOT(q0→q1) → X(q1)  
- Ψ⁻ : H(q0) → CNOT(q0→q1) → X(q1) → Z(q0)
"""
)

col1, col2 = st.columns([1, 1.6], gap="large")

# ---------------- Left: Gate Controls ----------------
with col1:
    st.header("Add Gates (click to apply)")

    if st.button("Step 1: H on q0", use_container_width=True):
        st.session_state.qc.h(0)
        st.session_state.history.append("H on q0")

    if st.button("Step 2: CNOT q0 → q1", use_container_width=True):
        st.session_state.qc.cx(0, 1)
        st.session_state.history.append("CNOT q0→q1")

    st.markdown("**Optional gates (transform Φ⁺ → other Bells):**")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Z on q0 (Φ⁺ → Φ⁻)"):
            st.session_state.qc.z(0)
            st.session_state.history.append("Z on q0")

    with c2:
        if st.button("X on q1 (Φ⁺ → Ψ⁺)"):
            st.session_state.qc.x(1)
            st.session_state.history.append("X on q1")

    if st.button("Apply X(q1) + Z(q0) (Ψ⁻)", use_container_width=True):
        st.session_state.qc.x(1)
        st.session_state.qc.z(0)
        st.session_state.history.append("X on q1 + Z on q0 (Ψ⁻)")

    st.divider()
    if st.button("Measure circuit", type="primary", use_container_width=True):
        st.session_state.measured = True
        st.session_state.counts = get_measurement_counts(st.session_state.qc, shots=shots, is_noisy=is_noisy)
        st.session_state.history.append(f"Measured → {st.session_state.counts}")

    st.divider()
    st.header("Quick actions")
    if st.button("Apply Full Φ⁺ (H → CNOT)"):
        st.session_state.qc.h(0); st.session_state.qc.cx(0,1)
        st.session_state.history.append("Applied H(q0) + CNOT(q0→q1) → Φ⁺ (approx)")

    if st.button("Apply Full Φ⁻ (H → CNOT → Z)"):
        st.session_state.qc.h(0); st.session_state.qc.cx(0,1); st.session_state.qc.z(0)
        st.session_state.history.append("Applied H(q0) + CNOT + Z(q0) → Φ⁻")

    st.divider()
    st.header("Operation Log")
    st.text_area("History", value="\n".join(st.session_state.history), height=220, disabled=True)

# ---------------- Right: Circuit, Statevector, Entanglement ----------------
with col2:
    st.header("Circuit & State")

    # draw circuit
    fig, ax = plt.subplots(figsize=(6, 2))
    st.session_state.qc.draw(output="mpl", ax=ax, style={"backgroundcolor": "#F7F7F7"})
    ax.axis("off")
    st.pyplot(fig)

    # compute statevector
    sv = get_statevector(st.session_state.qc)
    display_statevector(sv)

    # entanglement check
    st.subheader("Entanglement Status")
    try:
        ent = is_entangled(sv)
    except Exception as e:
        ent = False
        st.error(f"Entanglement check failed: {e}")

    if ent:
        st.success("✨ The state is ENTANGLED (two qubits are not separable).")
        # try to identify which Bell state (if close)
        label, fid = identify_bell_state(sv)
        if label is not None:
            st.markdown(f"**Identified as {label}** with fidelity **{fid:.3f}** (close match).")
        else:
            st.info(f"No close Bell state match (best fidelity {fid:.3f}).")
    else:
        st.info("⚪ The state is NOT entangled (separable).")

    st.divider()
    # measurement probabilities
    if st.session_state.measured:
        plot_probabilities(st.session_state.counts)
    else:
        st.subheader("Measurement Probabilities")
        st.info("Click Measure to run shots and show probabilities.")

st.divider()
st.caption("Built with Qiskit Aer + Streamlit — entanglement detection via reduced density matrix purity.")
