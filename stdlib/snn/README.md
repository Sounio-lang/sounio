# stdlib/snn

Spiking neural network and differentiable hypercomplex gate modules.

## Stiefel-ZD and AC-Merge Gates (`snn::stiefel_zd_gate`)

| Function | Description |
|---|---|
| `snn_stiefel_zd_forward(theta, h0, x1, x2, h1, h2)` | Forward 2-step Stiefel-ZD recurrence on $V_2(\mathbb{R}^7)$ |
| `snn_stiefel_zd_bptt_theta(theta, h0, x1, dh2)` | Exact analytical BPTT gradient `dL/dtheta` |
| `snn_ac_merge_forward(phase, u, m, v, alpha, out)` | Forward Differentiable Parenthesization AC-SSM merge |
| `snn_ac_merge_bptt_alpha(phase, u, m, v, dout)` | Exact analytical BPTT gradient `dL/dalpha` |
