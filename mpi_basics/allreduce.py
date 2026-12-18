from mpi4py import MPI

comm = MPI.COMM_WORLD

rank = comm.Get_rank()

data = rank + 1

total = comm.allreduce(data, op=MPI.PROD)

print(f"Rank {rank}: total = {total}")
