from mpi4py import MPI

comm = MPI.COMM_WORLD

rank = comm.Get_rank()

data = (rank + 1) * 10

all_data = comm.gather(data, root=0)

if rank == 0 or rank == 1:
    print(f"Gathered data: {all_data}")