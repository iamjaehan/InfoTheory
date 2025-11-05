function pF_next = finder_depth_feedback(pF_prev, ~, depths, lambda)
    if nargin < 4 || isempty(lambda), lambda = 0.2; end
    x = pF_prev .* exp(-lambda * double(depths));
    x(x < 0) = 0; s = sum(x);
    if s == 0
        pF_next = pF_prev;
    else
        pF_next = x / s;
    end
end
