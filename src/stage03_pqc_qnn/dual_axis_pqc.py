"""6-qubit dual-axis PQC with cyclic forward-reverse entanglement and dual-basis tomography."""

import torch
import torch.nn as nn
import pennylane as qml


class DualAxisPQCLayer(nn.Module):
    """Variational 6-qubit quantum layer with strictly 36 trainable parameters.

    Architecture (Methods Section 4.3):
        - Initial superposition: |psi_H> = H^{otimes 6} |0>^{otimes 6}
        - Layer 1: RY(q_sp,i * theta_1,i) (6 weights) + forward cyclic CNOT(i, (i+1)%6)
        - Layer 2: RZ(q_wv,i * theta_2,i) (6 weights) + reverse cyclic CNOT((i+1)%6, i)
        - Layer 3: U3(theta_3, phi, lam) consolidation + phase alignment (24 weights)
        - Dual-basis tomography: 6 <sigma_z> (+) 6 <sigma_x> -> [-1, 1]^{12}
    """

    def __init__(
        self,
        n_qubits: int = 6,
        device_name: str = "default.qubit",
        diff_method: str = "backprop",
        noise_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_qubits = n_qubits
        self.noise_p = noise_p

        # Strictly 6 + 6 + 24 = 36 trainable quantum parameters
        self.theta_1 = nn.Parameter(torch.randn(n_qubits) * 0.25)
        self.theta_2 = nn.Parameter(torch.randn(n_qubits) * 0.25)
        self.theta_3 = nn.Parameter(torch.randn(n_qubits, 4) * 0.25)

        if noise_p > 0.0 and device_name == "default.qubit":
            device_name = "default.mixed"
            diff_method = "best"
        self.dev = qml.device(device_name, wires=n_qubits)

        @qml.qnode(self.dev, interface="torch", diff_method=diff_method)
        def _circuit(q_sp, q_wv, t1, t2, t3):
            for i in range(n_qubits):
                qml.Hadamard(wires=i)

            # Layer 1: Spatial R_Y + forward cyclic CNOT ring
            for i in range(n_qubits):
                qml.RY(q_sp[..., i] * t1[i], wires=i)
                if noise_p > 0.0:
                    qml.DepolarizingChannel(noise_p, wires=i)
            for i in range(n_qubits):
                tgt = (i + 1) % n_qubits
                qml.CNOT(wires=[i, tgt])
                if noise_p > 0.0:
                    qml.DepolarizingChannel(noise_p, wires=i)
                    qml.DepolarizingChannel(noise_p, wires=tgt)

            # Layer 2: Wavelet R_Z + reverse cyclic CNOT ring
            for i in range(n_qubits):
                qml.RZ(q_wv[..., i] * t2[i], wires=i)
                if noise_p > 0.0:
                    qml.DepolarizingChannel(noise_p, wires=i)
            for i in range(n_qubits):
                ctrl = (i + 1) % n_qubits
                qml.CNOT(wires=[ctrl, i])
                if noise_p > 0.0:
                    qml.DepolarizingChannel(noise_p, wires=ctrl)
                    qml.DepolarizingChannel(noise_p, wires=i)

            # Layer 3: U3(theta, phi, lam) consolidation + phase rotation (24 weights)
            for i in range(n_qubits):
                qml.Rot(t3[i, 0], t3[i, 1], t3[i, 2], wires=i)
                qml.RZ(t3[i, 3], wires=i)
                if noise_p > 0.0:
                    qml.DepolarizingChannel(noise_p, wires=i)

            obs_z = [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
            obs_x = [qml.expval(qml.PauliX(i)) for i in range(n_qubits)]
            return obs_z + obs_x

        self._qnode = _circuit

    def forward(self, q_sp: torch.Tensor, q_wv: torch.Tensor) -> torch.Tensor:
        """Evaluate batched 12-dimensional dual-basis observables."""
        raw = self._qnode(q_sp, q_wv, self.theta_1, self.theta_2, self.theta_3)
        if q_sp.ndim == 1:
            return torch.stack(raw).float()
        return torch.stack(raw, dim=-1).float()
