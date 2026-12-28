"""Validate supported topology and physical inputs. Never repairs invalid input silently."""
function validate_body(s::BodySpec)
    s.dimension in (2,3) || throw(ArgumentError("Select 2D or 3D"))
    gravity_direction(s) in GRAVITY_DIRECTIONS[1:2*s.dimension] ||
        throw(ArgumentError("Choose a gravity direction along an axis of the body dimension"))
    s.station_spacing in (:uniform,:cosine) || throw(ArgumentError("Station spacing is uniform or cosine"))
    isfinite(s.gravity_acceleration) && s.gravity_acceleration >= 0 || throw(ArgumentError("Gravity must be nonnegative"))
    isempty(s.links) && throw(ArgumentError("A body needs at least one link"))
    s.surface_stations >= 2 || throw(ArgumentError("At least two surface stations are required"))
    s.ring_points >= 4 || throw(ArgumentError("At least four ring points are required"))
    n = s.dimension == 2 ? 3 : 6
    for (i,l) in enumerate(s.links)
        0 <= l.parent < i || throw(ArgumentError("Link $i: parent must precede child (no closed chains)"))
        l.joint in (:fixed,:free,:revolute,:prismatic) || throw(ArgumentError("Link $i: unsupported joint"))
        l.kind in (:soft,:rigid,:frame) || throw(ArgumentError("Link $i: choose soft, rigid or frame"))
        l.kind == :frame && l.length != 0 && throw(ArgumentError("Link $i: a frame has zero length"))
        isfinite(l.length) && (l.length > 0 || l.kind == :frame) || throw(ArgumentError("Link $i: length must be positive"))
        l.quadrature >= 1 || throw(ArgumentError("Link $i: quadrature must be positive"))
        length(l.rest_strain) == n && all(isfinite,l.rest_strain) || throw(ArgumentError("Link $i: invalid rest strain"))
        if l.kind == :soft
            length(l.orders) == n && all(>=(-1),l.orders) || throw(ArgumentError("Link $i: specify $n strain degrees, using -1 to disable"))
            l.quadrature>=maximum(l.orders)+1 || throw(ArgumentError("Link $i: use at least degree+1 Gauss points to integrate the strain basis"))
        end
        l.section.profile == :linear || haskey(SECTION_PROFILES, l.section.profile) ||
            throw(ArgumentError("Link $i: register the section profile $(l.section.profile) first"))
        link_stations(s,l) >= 2 || throw(ArgumentError("Link $i: at least two surface stations are required"))
        link_ring_points(s,l) >= 4 || throw(ArgumentError("Link $i: at least four ring points are required"))
        l.section.shape in (:circle,:ellipse,:rectangle) || throw(ArgumentError("Link $i: unsupported section"))
        s.dimension==3 && l.section.shape==:rectangle && link_ring_points(s,l)<5 && throw(ArgumentError("Rectangles require at least five ring points, including the seam"))
        for (name,cap) in (("base",l.base_cap),("tip",l.tip_cap))
            if s.dimension==3
                cap.rings >= 0 || throw(ArgumentError("Link $i: $name cap ring count must be nonnegative"))
            end
            min_points = s.dimension==2 ? 2 : l.section.shape==:rectangle ? 5 : 4
            cap.points >= min_points || throw(ArgumentError("Link $i: $name cap needs at least $min_points points"))
        end
        all(x->isfinite(x)&&x>0,(l.section.a0,l.section.a1,l.section.b0,l.section.b1)) || throw(ArgumentError("Link $i: section dimensions must be positive"))
        m=l.material
        isfinite(m.density) && m.density > 0 || throw(ArgumentError("Link $i: density must be positive"))
        if l.kind == :soft
            all(isfinite,(m.youngs_modulus,m.poisson_ratio,m.viscosity,m.shear_factor,m.axial_factor)) &&
                m.youngs_modulus>0 && -1<m.poisson_ratio<=0.5 && m.viscosity>=0 && m.shear_factor>0 && m.axial_factor>0 ||
                throw(ArgumentError("Link $i: invalid material properties"))
        end
        if l.attachment !== nothing
            g=l.attachment; d=s.dimension
            size(g)==(d+1,d+1) && all(isfinite,g) || throw(ArgumentError("Link $i: attachment must be a finite homogeneous pose"))
            isapprox(g[end,:],vcat(zeros(d),1);atol=1e-10) &&
                isapprox(g[1:d,1:d]'*g[1:d,1:d], Matrix{Float64}(I,d,d);atol=1e-8) &&
                isapprox(det(g[1:d,1:d]),1;atol=1e-8) || throw(ArgumentError("Link $i: attachment must be a proper rotation and translation"))
        end
    end
    return s
end

function validate_motions(motions,ndof)
    ids=[m.coordinate for m in motions]
    length(unique(ids))==length(ids) && all(i->1<=i<=ndof,ids) || throw(ArgumentError("Prescribed coordinates must be unique and within 1:$ndof"))
    for m in motions
        all(isfinite,(m.offset,m.rate,m.amplitude,m.frequency,m.phase)) && m.frequency>=0 || throw(ArgumentError("Invalid prescribed motion"))
    end
end
