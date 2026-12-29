"""Bicubic Fourier geometry and physical cylindrical derivatives on a moving section."""

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse

from .elements import cubic_basis, fourier_basis, gauss4
from .fourier import Spectrum, physical_modes, validate_spectrum
from .mesh import CubicMesh


def _fourier(phi, spectrum, coordinates):
    return np.asarray(
        jax.vmap(
            lambda p: fourier_basis(
                p, spectrum.n_tor, spectrum.n_period, modes=spectrum.modes, coordinates=coordinates
            )
        )(jnp.asarray(phi))
    )


@dataclass(frozen=True)
class HarmonicMesh:
    """Mean mesh and JOREK coordinate coefficients [node, harmonic, degree, R/Z]."""

    mean: CubicMesh
    x: np.ndarray
    nfp: int

    def __post_init__(self):
        if (
            self.x.ndim != 4
            or self.x.shape[0] != len(self.mean.x)
            or self.x.shape[2:] != (4, 2)
            or not np.isfinite(self.x).all()
        ):
            raise ValueError("Invalid harmonic coordinates")
        physical_modes(self.x.shape[1], self.nfp)
        if not np.array_equal(self.x[:, 0], self.mean.x):
            raise ValueError("Mean coordinates disagree with the mesh")

    @property
    def spectrum(self):
        return Spectrum(self.x.shape[1], self.nfp)

    def section(self, phi):
        """CubicMesh at one physical angle. The coordinate sine has a minus sign."""
        basis = _fourier([phi], self.spectrum, True)[0, 0]
        return replace(self.mean, x=np.einsum("nhdc,h->ndc", self.x, basis))


# Derivatives in computational coordinates (s, t, phi), followed by the
# six distinct entries of the Hessian. First index selects the cubic basis.
_JETS = ((0, 0), (1, 0), (2, 0), (0, 1), (4, 0), (5, 0), (0, 2), (3, 0), (1, 1), (2, 1))
_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


class ToroidalQuadrature:
    """Host quadrature on all elements and one periodic sector, weighted to a full torus.

    Rows are ordered by element, Gauss pair and plane. Columns of the sparse
    trial operators are ordered by global degree and then field harmonic.
    """

    def __init__(self, mesh: HarmonicMesh, spectrum: Spectrum, n_plane: int):
        mean = mesh.mean
        validate_spectrum(spectrum.n_tor, n_plane, spectrum.n_period, spectrum.modes)
        if mesh.nfp % spectrum.n_period:
            raise ValueError("n_period must divide the coordinate field period count")
        if n_plane <= (mesh.x.shape[1] - 1) * mesh.nfp // spectrum.n_period:
            raise ValueError("Too few planes to resolve the coordinate harmonics")
        self.mesh, self.spectrum = mesh, spectrum
        self.phi = 2 * np.pi * np.arange(n_plane) / (n_plane * spectrum.n_period)
        x, w = gauss4()
        basis = np.asarray(jax.vmap(cubic_basis)(jnp.repeat(x, 4), jnp.tile(x, 4)))
        ne = len(mean.vertex)
        self._basis = (basis[:, :, None] * mean.size[None, None]).transpose(1, 2, 0, 3, 4)
        self._coord = _fourier(self.phi, mesh.spectrum, True)
        jets = self._sample(mesh.x)
        self.r, self.z = jets[0].T
        rs, zs = jets[1].T
        rt, zt = jets[2].T
        rp, zp = jets[3].T
        det = rs * zt - rt * zs
        if np.any(self.r <= 0) or not np.all(det > 0) or not np.isfinite(jets).all():
            raise ValueError("Nonpositive radius or folded 3D element at quadrature")
        self.weight = (
            np.repeat(np.tile(np.kron(w, w), ne), n_plane) * (2 * np.pi / n_plane) * self.r * det
        )

        # Mapped gradient = transform @ (f_s, f_t, f_phi). In the toroidal
        # row subtract motion of the section before dividing by R.
        a, b, c, d = zt / det, -zs / det, -rt / det, rs / det
        zero = np.zeros_like(a)
        self.transform = np.array(
            [
                [a, b, zero],
                [c, d, zero],
                [-(rp * a + zp * c) / self.r, -(rp * b + zp * d) / self.r, 1 / self.r],
            ]
        )
        self._curvature = jets[4:]
        self.operators = self.trial(spectrum)

    def _sample(self, data, *, second=True):
        local = data[self.mesh.mean.vertex]
        pol = np.einsum("jeqvd,evhdc->jeqhc", self._basis, local, optimize=True)
        return np.stack(
            [
                (pol[j].reshape(-1, *pol.shape[-2:]).transpose(0, 2, 1) @ self._coord[:, k].T)
                .transpose(0, 2, 1)
                .reshape(-1, data.shape[-1])
                for j, k in (_JETS if second else _JETS[:4])
            ]
        )

    def coordinates(self, data):
        """Return GVEC values [point, component] and gradients [point, component, direction]."""
        if data.shape[:3] != self.mesh.x.shape[:3] or data.ndim != 4:
            raise ValueError("Expected the coordinate spectrum and degree layout")
        jets = self._sample(data, second=False)
        return jets[0], np.einsum("ijq,jqc->qci", self.transform, jets[1:4])

    def wall_load(self):
        """Integrate v grad(phi).n dA on the outer s=1 faces, in the coordinate basis."""
        mean = self.mesh.mean
        wall = np.all(mean.boundary[mean.vertex[:, 1:3]] == 2, axis=1)
        nodes = mean.vertex[wall]
        t, w = gauss4()
        basis = np.asarray(jax.vmap(cubic_basis)(jnp.ones_like(t), t))
        h = basis[:, :, None] * mean.size[wall][None, None]

        def sample(j, k):
            return np.einsum(
                "qevd,evhdc,ph->eqpc",
                h[:, j],
                self.mesh.x[nodes],
                self._coord[:, k],
                optimize=True,
            )

        r = sample(0, 0)[..., 0]
        rt, zt = np.moveaxis(sample(2, 0), -1, 0)
        rp, zp = np.moveaxis(sample(0, 1), -1, 0)
        # The outer normal has phi component (R_t Z_phi - Z_t R_phi) / |dA|.
        flux = (rt * zp - zt * rp) / r
        local = np.einsum("qevd,ph,eqp,q->evdh", h[:, 0], self._coord[:, 0], flux, w, optimize=True)
        load = np.zeros((int(mean.index.max()) + 1, self.mesh.spectrum.n_tor))
        np.add.at(load, mean.index[nodes], local)
        return load.ravel() * (2 * np.pi / len(self.phi))

    def potential(self, coefficients, f0):
        """Compute grad(chi) and grad(|grad(chi)|²) for chi = correction - F0 phi."""
        if coefficients.shape != (*self.mesh.x.shape[:3], 1):
            raise ValueError("Expected scalar potential in the coordinate spectrum")
        jets = self._sample(coefficients)[..., 0]
        jets[3] -= f0
        field = np.einsum("ijq,jq->qi", self.transform, jets[1:4])
        # Chain rule for the Hessian in (R,Z,phi), scaled along phi by
        # 1/R on both indices. The derivative of 1/R is included separately.
        h = np.empty_like(self.transform)
        for (i, j), val in zip(
            _PAIRS, jets[4:] - np.einsum("kqc,qc->kq", self._curvature, field[:, :2]), strict=True
        ):
            h[i, j] = h[j, i] = val
        grad = 2 * np.einsum(
            "ijq,jkq,lkq,ql->qi", self.transform, h, self.transform, field, optimize=True
        )
        grad[:, 0] -= 2 * field[:, 2] ** 2 / self.r
        return field, grad

    def trial(self, spectrum, *, coordinates=False, laplacian=True):
        """Tabulate value, R, Z, physical phi gradient and cylindrical Laplacian."""
        mean = self.mesh.mean
        validate_spectrum(
            spectrum.n_tor,
            len(self.phi),
            self.spectrum.n_period,
            physical_modes(spectrum.n_tor, spectrum.n_period, spectrum.modes),
        )
        angular = _fourier(self.phi, spectrum, coordinates)
        cols = np.repeat(mean.index[mean.vertex].reshape(-1, 16), 16, axis=0)
        rows = np.arange(len(cols) + 1) * 16
        pol = [
            sparse.csr_matrix(
                (part.ravel(), cols.ravel(), rows), shape=(len(cols), int(mean.index.max()) + 1)
            )
            for part in self._basis
        ]

        def local(k):
            j, p = _JETS[k]
            return sparse.kron(pol[j], angular[:, p], format="csr")

        def combination(matrices, factors):
            return sum(
                m.multiply(f[:, None]) for m, f in zip(matrices, factors, strict=True)
            ).tocsr()

        first = [local(k) for k in range(1, 4)]
        grad = [combination(first, row) for row in self.transform]
        if not laplacian:
            return (local(0), *grad)
        metric = np.einsum("ijq,ikq->jkq", self.transform, self.transform)
        trace = np.stack([metric[i, j] * (1 if i == j else 2) for i, j in _PAIRS])
        lap = combination((local(k) for k in range(4, 10)), trace)
        drift = -np.einsum("kq,kqc->cq", trace, self._curvature)
        drift[0] += 1 / self.r
        lap += combination(grad[:2], drift)
        return (local(0), *grad, lap)
