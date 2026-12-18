from mpi4py import MPI

comm = MPI.COMM_WORLD

rank = comm.Get_rank()

if rank == 0:
    data = [10, 20, 30, 40]
else:
    data = None

my_data = comm.scatter(data, root=0)

print(f"Rank {rank} received: {my_data}")