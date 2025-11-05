function pF_next = finder_belief_relax(pF_prev, pH_prev, depths, eta)
% pF_next = (1-eta)*pF_prev + eta*pH_prev
    if nargin<4 || isempty(eta), eta = 0.1; end
    pF_next = (1-eta)*pF_prev + eta*pH_prev;
end
