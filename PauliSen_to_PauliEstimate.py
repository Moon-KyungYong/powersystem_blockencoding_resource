from collections import Counter
import pennylane.estimator as qre

def ps_to_qre(ps, num_qubits):
    counts = Counter()
    one_norm = 0.0

    for pw, coeff in ps.items():
        word = "".join(op for _, op in sorted(pw.items()))
        if word != "":
            counts[word] += 1
        one_norm += abs(coeff)

    return qre.PauliHamiltonian(
        num_qubits=num_qubits,
        pauli_terms=dict(counts),
        one_norm=float(one_norm)
    )