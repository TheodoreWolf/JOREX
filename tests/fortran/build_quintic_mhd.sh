#!/usr/bin/env bash
# Build in an empty temporary directory. Only n_order changes in mod_settings.
set -eu
src=${1:?pass the absolute path of the JOREK source tree}
here=$(cd "$(dirname "$0")" && pwd)
touch version.h
sed -E 's/(:: n_order +)=[ ]*3 /\1= 5 /' "$src/models/mod_settings.f90" > mod_settings.f90
gfortran -cpp -O2 -DGAUSS_ORDER=8 -ffp-contract=off -fcheck=bounds -ffree-line-length-none -I. \
    mod_settings.f90 "$src/models/model199/mod_model_settings.f90" \
    "$src/models/mod_parameters.f90" "$src/models/constants.f90" \
    "$src/elements/gauss.f90" "$src/elements/mod_basisfunctions.f90" \
    "$src/elements/mod_node_indices.f90" "$here/fixture.f90" "$here/quintic_wall.f90" \
    "$src/elements/basis_at_gaussian.f90" "$src/models/model199/mod_elt_matrix.f90" \
    "$src/models/model199/mod_boundary_conditions.f90" "$src/communication/update_values.f90" \
    "$src/diagnostics/energy.f90" "$here/quintic_mhd.f90" -o probe
