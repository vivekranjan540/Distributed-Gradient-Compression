from mpi4py import MPI

comm = MPI.COMM_WORLD

rank = comm.Get_rank()

if rank == 0:
    data = 7
    comm.send(data, dest=1)
    data2 = comm.recv(source=1)
    print(f"Rank 0 received: {data2}")

elif rank == 1:
    data = comm.recv(source=0)
    print(f"Rank 1 received: {data}")
    data2 = 49
    comm.send(data2, dest=0)