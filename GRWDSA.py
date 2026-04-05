import numpy as np
import random

class Duck:
    g = None
    gbest = float('+inf')

    def __init__(self, dimension, xrange, targetFunc):
        self.d = dimension
        self.xmin, self.xmax = xrange
        self.targetFunc = targetFunc
        self.x = np.random.rand(self.d) * (self.xmax - self.xmin) + self.xmin
        self.pbest = float('+inf')  # 对于这个粒子来说的最好适应度
        self.p = self.x  # 对于这个粒子来说的最好位置
        self.updateFitness()

    def clipX(self):
        self.x[self.x > self.xmax] = self.xmax
        self.x[self.x < self.xmin] = self.xmin

    def updateFitness(self):
        fitness = self.fitness()
        if fitness < self.pbest:
            self.pbest = fitness
            self.p = self.x
            if self.pbest < Duck.gbest:
                Duck.gbest = self.pbest
                Duck.g = self.p

    def fitness(self, x=None):
        if x is None:
            return self.targetFunc(self.x)
        else:
            return self.targetFunc(x)

class DSA:
    def __init__(self, particleNum, dimension, iterTimes, targetFunc, xran, P=0.5, FP=0.618):
        Duck.g = None
        Duck.gbest = float('+inf')
        self.particleNum = particleNum
        self.dimension = dimension
        self.tmax = iterTimes
        self.P = P
        self.FP = FP
        self.particles = [Duck(dimension, xran, targetFunc) for i in range(particleNum)]

    def run(self):
        self.gbestList = []
        indice = [i for i in range(len(self.particles))]
        for t in range(1, self.tmax + 1):
            K = np.sin(2 * np.random.random()) + 1
            Miu = K * (1 - t / self.tmax)
            CF1 = 1 / self.FP * np.random.random()
            CF2 = 1 / self.FP * np.random.random()
            KF1 = 1 / self.FP * np.random.random()
            KF2 = 1 / self.FP * np.random.random()
            # Exploration phase Begin
            for i, particle in enumerate(self.particles):
                if self.P > np.random.random():
                    gaussian_noise = np.random.normal(0, 1, self.dimension) # gaussian_noise
                    particle.x = particle.x + Miu * particle.x * np.sign(np.random.random() - 0.5) + gaussian_noise # add gaussian_noise
                else:
                    remain = list(indice)
                    remain.remove(i)
                    j = random.choice(remain)
                    particle.x = particle.x + CF1 * (Duck.g - particle.x) + CF2 * (self.particles[j].x - particle.x)
            for particle in self.particles:
                particle.clipX()
                particle.updateFitness()
            # Exploration phase End
            # ========================
            # Exploitation phase Begin
            for i, particle in enumerate(self.particles): # use X(t + 1) = Gaussian(x_{best}^{t},\sigma)+(r3*x_{best} - r4*x_{t})
                r3 = np.random.random()
                r4 = np.random.random()
                sigma = np.log(t) / t * (particle.x - Duck.g)
                new_x = Gaussian(Duck.g, sigma) + (r3 * Duck.g - r4 * particle.x)
                particle.x = new_x
                particle.clipX()
                particle.updateFitness()
            self.gbestList.append(Duck.gbest)
        return Duck.gbest, Duck.g, list(self.gbestList)

def Gaussian(mean, stddev):
    return mean + stddev * np.random.randn(*mean.shape)
