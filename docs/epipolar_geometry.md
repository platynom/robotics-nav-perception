# Stereo Epipolar Geometry & Disparity–Depth Derivation

## 1. Two-View Camera Model & Epipolar Constraint

Consider a stereo pair with left optical center $O_L$ at the world origin and right camera rotated by $R \in SO(3)$ and translated by baseline vector $\mathbf{t} \in \mathbb{R}^3$:

$$P_L = K_L \begin{bmatrix} I & \mathbf{0} \end{bmatrix}, \qquad P_R = K_R \begin{bmatrix} R & \mathbf{t} \end{bmatrix}$$

For a 3D scene point $\mathbf{X} = [X, Y, Z]^T$ observed in normalized camera coordinates $\hat{\mathbf{x}}_L = K_L^{-1}\tilde{\mathbf{x}}_L$ and $\hat{\mathbf{x}}_R = K_R^{-1}\tilde{\mathbf{x}}_R$, coplanarity of the baseline $\mathbf{t}$ and rays $\hat{\mathbf{x}}_L$, $R^T\hat{\mathbf{x}}_R$ yields the **Essential Matrix** constraint:

$$\hat{\mathbf{x}}_R^T E \, \hat{\mathbf{x}}_L = 0, \qquad E = [\mathbf{t}]_\times R$$

Substituting pixel coordinates $\tilde{\mathbf{x}} = [u, v, 1]^T$ gives the **Fundamental Matrix** epipolar constraint:

$$\tilde{\mathbf{x}}_R^T F \, \tilde{\mathbf{x}}_L = 0, \qquad F = K_R^{-T} E K_L^{-1}$$

where $\mathbf{l}_R = F\tilde{\mathbf{x}}_L$ is the epipolar line in the right image on which $\tilde{\mathbf{x}}_R$ must lie.

---

## 2. Stereo Rectification & Disparity–Depth Derivation

After **epipolar rectification**, both cameras share identical intrinsics $K$, zero relative rotation ($R = I$), and pure horizontal baseline translation $\mathbf{t} = [-B, 0, 0]^T$ along the $X$-axis. Substituting into $E$:

$$E = [\mathbf{t}]_\times I = \begin{bmatrix} 0 & 0 & 0 \\ 0 & 0 & B \\ 0 & -B & 0 \end{bmatrix} \implies v_L = v_R$$

Corresponding points lie on the **same horizontal scanline** ($v_L = v_R$). From the pinhole projection of $\mathbf{X} = [X, Y, Z]^T$ onto both rectified cameras:

$$u_L = c_x + f \frac{X}{Z}, \qquad u_R = c_x + f \frac{X - B}{Z}$$

Subtracting the two horizontal pixel coordinates defines **horizontal disparity** $d$:

$$d = u_L - u_R = f \frac{X}{Z} - f \frac{X - B}{Z} = \frac{f \cdot B}{Z}$$

Solving for depth $Z$ yields the fundamental stereo triangulation equation:

$$Z = \frac{f \cdot B}{d}$$

---

## 3. Depth Sensitivity & Robotics Design Trade-offs

Differentiating $Z(d) = fB / d$ with respect to disparity $d$:

$$\frac{\partial Z}{\partial d} = -\frac{f \cdot B}{d^2} = -\frac{Z^2}{f \cdot B} \implies \sigma_Z \approx \frac{Z^2}{f \cdot B}\,\sigma_d$$

Stereo depth error grows **quadratically** with range $Z$ and inversely with focal length $f$ and baseline $B$. For $f = 763\text{ px}$ and sub-pixel matching uncertainty $\sigma_d = 0.5\text{ px}$:

| Range $Z$ (m) | Compact Stereo ($B = 0.12\text{ m}$) $\sigma_Z$ (m) | Wide-Baseline Stereo ($B = 0.54\text{ m}$) $\sigma_Z$ (m) |
| ---: | ---: | ---: |
| 2.0 | 0.022 | 0.005 |
| 5.0 | 0.137 | 0.030 |
| 10.0 | 0.546 | 0.121 |
| 20.0 | 2.184 | 0.485 |
| 30.0 | 4.915 | 1.092 |

### Comparison with Phase 3 Monocular Geometry
- **Stereo ($Z = fB/d$)** makes **zero prior assumptions** about object physical height $H_{\text{real}}$ or flat ground, so it handles non-standard cone heights, slopes, and elevated stop signs identically—at the cost of dual calibrated cameras and $O(Z^2)$ disparity quantization noise.
- **Monocular (Phase 3)** requires only a single dashcam ($B=0$) and achieves high precision for standardized ground-contact infrastructure when $H_{\text{real}}$ and camera pitch $\theta$ match calibration, making it attractive for low-cost edge robots.

![Stereo Epipolar Geometry and Depth Uncertainty](../results/extra_credit/epipolar_diagram.png)
