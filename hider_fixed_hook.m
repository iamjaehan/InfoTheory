function pH_next = hider_fixed_hook(~, pH_prev)
    % depths는 무시하고, 하이더 분포를 그대로 유지
    pH_next = pH_prev;
end
