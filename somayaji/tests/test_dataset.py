import hashlib, tempfile, unittest
from pathlib import Path
from PIL import Image
from somayaji.dataset import Manifest,Pair,Photo,Artifact,audit
from test_environmental_intelligence import sample

class Dataset(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=".");self.root=Path(self.temp.name)
        self.o=sample()[0]
        self.p=self.pair("p",self.o)
    def tearDown(self): self.temp.cleanup()
    def photo(self,id,color,obs):
        path=self.root/(id+".png");Image.new("RGB",(4,4),color).save(path)
        return Photo(photo_id=id,camera_id="cam",scene_id="scene-"+obs.episode_id,captured_at=obs.scene_time,latitude=obs.scene_lat,longitude=obs.scene_lon,exposure_and_illumination="synthetic",image=Artifact(path=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source="synthetic",permission="synthetic",permission_reference="test",usage="research_only"))
    def pair(self,id,obs):
        return Pair(pair_id=id,reference=self.photo(id+"r",(20,20,20),obs),target=self.photo(id+"t",(100,100,100),obs),observation=obs,alignment_checked=True,comparable_lighting_checked=True)
    def manifest(self,*pairs,kind="synthetic"):return Manifest(dataset_id="test",kind=kind,pairs=list(pairs))
    def test_empty_not_ready(self):self.assertFalse(audit(self.manifest(kind="observed"),self.root)["ready_for_empirical_evaluation"])
    def test_fixture_audits(self):
        r=audit(self.manifest(self.p),self.root);self.assertEqual(r["count"],1);self.assertFalse(r["ready_for_empirical_evaluation"])
    def test_hash_mismatch(self):
        self.p.target.image.sha256="0"*64;self.assertIn("hash",audit(self.manifest(self.p),self.root)["rejected"][0]["reason"])
    def test_permission_gate(self):
        self.p.target.image.permission="unverified";self.assertIn("Permission",audit(self.manifest(self.p),self.root)["rejected"][0]["reason"])
    def test_path_escape(self):
        self.p.target.image.path="../outside.png";self.assertIn("escapes",audit(self.manifest(self.p),self.root)["rejected"][0]["reason"])
    def test_camera_gate(self):
        self.p.target.camera_id="other";self.assertIn("fixed-camera",audit(self.manifest(self.p),self.root)["rejected"][0]["reason"])
    def test_timestamp_gate(self):
        self.p.target.captured_at="2026-12-01T05:00Z";self.assertIn("timestamp",audit(self.manifest(self.p),self.root)["rejected"][0]["reason"])
    def test_split_leakage(self):
        q=self.pair("q",sample()[-1]);q.target.scene_id=self.p.target.scene_id
        with self.assertRaisesRegex(ValueError,"leakage"):audit(self.manifest(self.p,q),self.root)
    def test_synthetic_not_observed(self):
        self.assertEqual(audit(self.manifest(self.p,kind="observed"),self.root)["count"],0)
