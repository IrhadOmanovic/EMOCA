import pickle, numpy as np, torch
class SRenderY:
    def __init__(self, image_size, obj_filename, uv_size=256, rasterizer_type='pytorch3d'):
        d = pickle.load(open('assets/FLAME/geometry/generic_model.pkl', 'rb'), encoding='latin1')
        f = torch.tensor(np.array(d['f'], dtype=np.int64), dtype=torch.long)[None]
        self.faces = f
        self.dense_faces = f
        self.uvcoords = torch.zeros((1, 5023, 3))
        self.uvfaces = f
        self.raw_uvcoords = self.uvcoords
        self.face_uvcoords = torch.zeros((1, f.shape[1], 3, 2))
        self.face_colors = torch.ones((1, f.shape[1], 3, 3))
        self.constant_factor = torch.ones((1, 9))
    def __call__(self, verts, trans_verts, albedo, lightcode=None, **kw):
        B, V, _ = verts.shape
        z = torch.zeros((B, 3, 256, 256), device=verts.device)
        return {'grid': torch.zeros((B, 256, 256, 2)), 'images': z, 'alpha_images': z[:, :1], 'normal_images': z, 'normals': z, 'transformed_normals': z}
    def world2uv(self, verts): return torch.zeros((verts.shape[0], 3, 256, 256))
    def add_SHlight(self, normals, light): return torch.ones_like(normals)
    def render_shape(self, *a, **kw): z = torch.zeros((1, 3, 256, 256)); return z, z, torch.zeros((1, 256, 256, 2)), z[:, :1]
    def to(self, *a, **kw): return self
