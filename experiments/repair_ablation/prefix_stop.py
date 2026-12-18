"""Build shortest-argmin tables for nested prefixes. No model inference or I/O."""
from math import isfinite

def suffix_minima(costs):
    """costs[0:K+1] includes lookup. The resulting entry i is min(C[i+1:])."""
    if not costs or any(c<=0 or not isfinite(c) for c in costs):
        raise ValueError("costs must be positive and finite")
    tail=[float('inf')]*len(costs)
    for j in range(len(costs)-2,-1,-1):
        tail[j]=min(costs[j+1],tail[j+1])
    return tail

def decision_table(costs, probability, tail=None):
    """Look up conditional q[j] lazily. Uses the earliest sufficient stop.
    With fixed estimates, return (D[0..K], last scored positive depth).
    Cost profile and tail can be shared by different match lengths.
    """
    if tail is None:
        tail=suffix_minima(costs)
    K=len(costs)-1
    best=0
    minimum=costs[0]
    table=[0]
    p=y=1.
    for i in range(1,K+1):
        q=probability(i)
        if not 0<=q<=1:
            raise ValueError("probability outside [0, 1]")
        p*=q
        y+=p
        score=costs[i]/y
        if score<minimum:
            best,minimum=i,score
        table.append(best)
        if i<K and tail[i]/(y+(K-i)*p)>=minimum:
            table.extend([best]*(K-i))
            return table,i
    return table,K

def exhaustive(costs,probability):
    """Direct shortest-argmin by enumerating each feasible set independently."""
    scores=[costs[0]]
    p=y=1.
    for j in range(1,len(costs)):
        p*=probability(j)
        y+=p
        scores.append(costs[j]/y)
    return [min(range(d+1),key=scores.__getitem__) for d in range(len(costs))],scores
