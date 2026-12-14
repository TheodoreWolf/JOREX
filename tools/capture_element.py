"""Capture a model 199 element from a disposable JOREK checkout."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

SOURCE_SHA256 = "b518fd5a4a87b8c90b7880d8151db7c86ab725aa59298a6998e4827fc3e8e110"
DUMP = """if (all(element%vertex == [268,282,283,269])) then
  block
    integer :: unit, node
    open(newunit=unit,file='element199.bin',access='stream',form='unformatted',status='new')
    write(unit) element%vertex, element%size
    do node=1,4
      write(unit) nodes(node)%x, nodes(node)%values(:,:,1:6), nodes(node)%deltas(:,:,1:6)
    end do
    write(unit) psi_axis, psi_bnd, current_source, eq_g, ELM, RHS
    close(unit)
  end block
end if
"""


MESH_DUMP = """block
  integer :: unit
  character(80) :: dumpfile
  character(3) :: mpi_rank
  call get_environment_variable("OMPI_COMM_WORLD_RANK",mpi_rank)
  write(dumpfile,'("mesh_",4(I4.4,"_"),A,".bin")') element%vertex,trim(mpi_rank)
  open(newunit=unit,file=trim(dumpfile),access='stream',form='unformatted',status='new')
  write(unit) element%vertex,current_source,eq_g,ELM,RHS
  close(unit)
end block
"""


def instrument(root, mesh):
    source = root / "models/model199/mod_elt_matrix_fft.f90"
    if sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected the unmodified model 199 source from JOREK 638fdb26833e")
    marker = "return\nend subroutine element_matrix_fft"
    code = source.read_text()
    if code.count(marker) != 1:
        raise ValueError("Cannot find a unique exit from element_matrix_fft")
    source.write_text(code.replace(marker, (MESH_DUMP if mesh else DUMP) + marker))


def pack(dump, output):
    with dump.open("rb") as stream:

        def read(*shape, dtype="<f8"):
            count = int(np.prod(shape))
            return np.fromfile(stream, dtype, count).reshape(shape, order="F")

        data = {"vertex": read(4, dtype="<i4"), "size": read(4, 4)}
        nodes = [(read(4, 2), read(3, 4, 6), read(3, 4, 6)) for _ in range(4)]
        for key, arrays in zip(("x", "values", "deltas"), zip(*nodes), strict=True):
            data[key] = np.stack(arrays)
        data["psi_axis"], data["psi_bnd"] = read(), read()
        data["current_source"] = read(4, 4)
        data["eq_g"] = read(4, 6, 4, 4).transpose(2, 3, 0, 1)
        data["ELM"], data["RHS"] = read(288, 288), read(288)
        if stream.read(1) or data["vertex"].tolist() != [268, 282, 283, 269]:
            raise ValueError("Unexpected record layout or element")
    if not all(np.isfinite(array).all() for array in data.values()):
        raise ValueError("Non-finite reference data")
    np.savez_compressed(output, **data)


def pack_mesh(directory, restart, output):
    """Order rank-local records by connectivity and verify shared elements."""
    import h5py

    with h5py.File(restart) as h5:
        vertices = np.ascontiguousarray(h5["vertex"][:].T)
    index = {tuple(row): i for i, row in enumerate(vertices)}
    if vertices.shape != (476, 4) or len(index) != len(vertices):
        raise ValueError("Expected 476 unique tear_circ_199 elements")
    # Binary stream from MESH_DUMP. The first axis varies fastest in Fortran.
    record = np.dtype(
        [
            ("vertex", "<i4", (4,)),
            ("current", "<f8", (4, 4)),
            ("fields", "<f8", (4, 4, 6, 4)),
            ("ELM", "<f8", (288, 288)),
            ("RHS", "<f8", (288,)),
        ]
    )
    matrices = np.empty((len(vertices), 288, 288))
    rhs = np.empty((len(vertices), 288))
    seen = {}
    for path in sorted(directory.glob("mesh_*.bin")):
        raw = path.read_bytes()
        data = np.frombuffer(raw, dtype=record)
        if len(data) != 1:
            raise ValueError(f"Unexpected stream length in {path}")
        item = data[0]
        i = index[tuple(item["vertex"])]
        digest = sha256(raw).digest()
        if i in seen and seen[i] != digest:
            raise ValueError(f"Inconsistent MPI copies of element {i + 1}")
        seen[i] = digest
        matrices[i] = item["ELM"].T
        rhs[i] = item["RHS"]
    if len(seen) != len(vertices):
        raise ValueError(f"Only {len(seen)} unique elements captured")
    if not np.isfinite(matrices).all() or not np.isfinite(rhs).all():
        raise ValueError("Non-finite reference data")
    output.mkdir()
    for name, array in (("vertex", vertices), ("ELM", matrices), ("RHS", rhs)):
        np.save(output / name, array)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    edit = commands.add_parser("instrument")
    edit.add_argument("checkout", type=Path)
    edit.add_argument("--mesh", action="store_true", help="Capture every element under Open MPI")
    mesh = commands.add_parser("pack-mesh")
    mesh.add_argument("directory", type=Path)
    mesh.add_argument("restart", type=Path)
    mesh.add_argument("output", type=Path)
    convert = commands.add_parser("pack")
    convert.add_argument("dump", type=Path)
    convert.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "instrument":
        instrument(args.checkout, args.mesh)
    elif args.command == "pack-mesh":
        pack_mesh(args.directory, args.restart, args.output)
    else:
        pack(args.dump, args.output)
