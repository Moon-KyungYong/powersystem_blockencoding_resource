import numpy as np
from itertools import product
import pennylane as qml  
from pennylane.pauli import PauliSentence, PauliWord

def pauli_decompose_to_pennylane(A, tol=1e-12):
    A = np.asarray(A, dtype=complex)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square matrix.")

    orig_dim = A.shape[0]
    n = int(np.ceil(np.log2(orig_dim)))
    new_dim = 2**n
    
    if orig_dim != new_dim:
        A_padded = np.eye(new_dim, dtype=complex)
        A_padded[:orig_dim, :orig_dim] = A
        A = A_padded

    paulis_ops = {"I": np.eye(2), "X": qml.PauliX.compute_matrix(), 
                  "Y": qml.PauliY.compute_matrix(), "Z": qml.PauliZ.compute_matrix()}

    # 결과를 담을 PauliSentence 객체 생성
    sentence = PauliSentence()

    for labels in product("IXYZ", repeat=n):
        label = "".join(labels)
        
        # 행렬 표현 계산 (Kronecker product)
        P = paulis_ops[labels[0]]
        for l in labels[1:]:
            P = np.kron(P, paulis_ops[l])

        # 계수 계산
        c = np.trace(P @ A) / new_dim

        if abs(c) > tol:
            # 1. 'IXYZ' 문자열을 PennyLane의 PauliWord로 변환
            # 예: "IXZ" -> {0: I, 1: X, 2: Z}
            word_dict = {i: op for i, op in enumerate(label) if op != "I"}
            word = PauliWord(word_dict)
            
            # 2. PauliSentence에 추가
            sentence[word] = c

    return sentence