from mpi4py import MPI

comm = MPI.COMM_WORLD

rank = comm.Get_rank()

data = rank + 1

total = comm.reduce(data, op=MPI.PROD, root=0)

if rank == 0:
    print(f"Total = {total}")