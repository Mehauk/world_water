struct LeanFrame {
    alpha_max: f32,
    alpha_min: f32,
}

fn lean_eigen(cov: vec3<f32>) -> LeanFrame {
    let mxx = max(cov.x, 0.0);
    let myy = max(cov.y, 0.0);
    let mxy = cov.z;
    let half = (mxx + myy) * 0.5;
    let radius = sqrt(max((mxx - myy) * (mxx - myy) * 0.25 + mxy * mxy, 0.0));
    return LeanFrame(sqrt(max(half + radius, 0.0)), sqrt(max(half - radius, 0.0)));
}

fn lean_perceptual_roughness(frame: LeanFrame, gain: f32) -> f32 {
    let alpha = sqrt(max(frame.alpha_max * frame.alpha_min, 0.0));
    return sqrt(alpha) * gain;
}
