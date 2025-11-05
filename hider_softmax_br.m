function pH_next = hider_softmax_br(depths, pH_prev, tauH)
% pH_next(s) ∝ exp( d_{pF}(s) / tauH )
    if nargin<3 || isempty(tauH), tauH = 1.0; end
    x = exp(double(depths)/tauH);
    x(~isfinite(x))=0; Z=sum(x);
    if Z==0, pH_next=pH_prev; else, pH_next=x/Z; end
end
