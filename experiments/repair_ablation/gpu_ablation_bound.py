"""Use Eq. 8 to compile one depth table per suffix length.
The inputs are the archived profile, frozen estimator, and hardware costs.
"""
from prefix_stop import decision_table, suffix_minima

class BoundedPolicy:
    def __init__(self,cost,estimator,min_match,max_match):
        K=max(cost.depths)
        if cost.depths!=tuple(range(K+1)):
            raise ValueError("All depths from 0 to K must have measured costs.")
        self.K=K
        costs=[cost.cost(i) for i in range(K+1)]
        tail=suffix_minima(costs)
        self.entries={}
        self.stops={}
        for b in range(min_match,max_match+1):
            counts=estimator.counts.get(estimator._bucket(b),{})
            def prob(j):
                good,bad=counts.get(j,(0,0))
                return (estimator.alpha+good)/(estimator.alpha+estimator.beta+good+bad)
            table,h=decision_table(costs,prob,tail)
            self.entries[b]=tuple(table)
            self.stops[b]=h

    def choose(self,available,remaining,bucket=0):
        if available<0 or remaining<0:
            raise ValueError("Invalid depth or remaining length.")
        d=min(available,remaining-1,self.K)
        if d<=0:
            return 0
        if bucket not in self.entries:
            raise ValueError("Uncalibrated suffix-length index.")
        return self.entries[bucket][d]
