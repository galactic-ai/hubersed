"""Pool over several nodes for prospector fits, with one MPI process per node.

Each process loads the SSPs and forks its workers, which share them. Rank 0 runs the sampler, and MPI
carries the parameters and the likelihoods between the nodes.
"""

import time

import numpy as np


class NodePool:
    """Map over the nodes. Rank 0 uses it as the pool of ``fit_model``.

    Parameters
    ----------
    comm : mpi4py.MPI.Comm
        Communicator with one rank per node.
    local : multiprocessing.pool.Pool
        The forked workers of this node.
    """

    def __init__(self, comm, local):
        self.comm, self.local = comm, local

    def map(self, f, tasks):
        """Return ``[f(t) for t in tasks]`` in order, with the tasks split evenly over the nodes."""
        mine, *others = np.array_split(np.asarray(tasks), self.comm.size)
        for rank, block in enumerate(others, start=1):
            self.comm.send((f, block), dest=rank)
        out = self.local.map(f, mine)
        for rank in range(1, self.comm.size):
            out += self.comm.recv(source=rank)
        return out

    def close(self):
        """Stop ``serve`` on the other nodes."""
        for rank in range(1, self.comm.size):
            self.comm.send(None, dest=rank)


def serve(comm, local):
    """Run the blocks that rank 0 sends on this node's workers until it closes the pool."""
    while True:
        while not comm.iprobe(source=0):
            time.sleep(0.005)  # a blocking recv would keep one core busy
        message = comm.recv(source=0)
        if message is None:
            return
        comm.send(local.map(*message), dest=0)
