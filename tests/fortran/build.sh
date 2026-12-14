#!/usr/bin/env bash
# Compile in a temporary directory. The upstream checkout stays untouched.
set -eu
src=${1:?pass the absolute path of the JOREK source tree}
here=$(cd "$(dirname "$0")" && pwd)
# constants.f90 includes this generated file for unrelated build metadata.
touch version.h
gfortran -cpp -O2 -ffp-contract=off -fcheck=bounds -ffree-line-length-none -I. \
    "$src/models/mod_settings.f90" "$src/models/model199/mod_model_settings.f90" \
    "$src/models/mod_parameters.f90" "$src/models/constants.f90" \
    "$src/elements/gauss.f90" "$src/elements/mod_basisfunctions.f90" \
    "$here/fixture.f90" "$src/elements/basis_at_gaussian.f90" \
    "$src/models/model199/mod_elt_matrix.f90" "$here/probe.f90" -o probe
