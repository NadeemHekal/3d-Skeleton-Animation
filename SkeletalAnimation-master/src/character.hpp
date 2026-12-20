// character.hpp: makes UNRIGGED human meshes (no bones, no weights, no
// animation) move with the Mixamo animations. Two characters: female and male.
//
// Limitation addressed (Puppeteer, NeurIPS 2025): automatic rigging there needs
// a transformer trained on 59,400 rigged models. Here, with no training data:
//
//   0. Clean-up: a display stand under the feet (much wider than the feet) is
//      detected and removed.
//   1. Auto-rig: a humanoid template skeleton, written relative to the mesh's
//      bounding box, is placed on the mesh, then each joint is moved to the
//      centre of the mesh's cross-section around it.
//   2. Skin weights: each vertex gets the two closest bones (weight ~ 1/d^4)
//      of its own body region. Regions come from the shape itself: at every
//      height we look for the empty gap between the torso and the hanging arm,
//      and for the gap between the legs (the crotch). Near the shoulders and
//      hips the torso and limb bones are blended for a smooth deformation.
//   3. Retargeting: every character bone copies the ROTATION CHANGE of the
//      matching Mixamo bone, corrected so the two rest poses line up (these
//      meshes have their arms down, the Mixamo skeleton is in T-pose).
//   4. Linear Blend Skinning (as in the Pietri et al. compression paper), on the
//      CPU: v' = sum_i w_i * M_i * v.
//
// This file is included by main.cpp, after the Mixamo skeleton code.

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <algorithm>
#include <map>
#include <set>
#include <tuple>
#include <assimp/postprocess.h>
#include <cstdlib>

// The bones that move one vertex, and how much each one counts.
struct Influence
{
	int joint[4];   // up to 4 bones per vertex
	float weight[4];
};

// One joint of a character's own (auto-made) skeleton.
struct RJoint
{
	std::string name;
	int parent;
	glm::vec3 bind;    // rest position on the mesh
	bool hasAim;       // the bone runs from `bind` to `aim`
	glm::vec3 aim;
	int src, srcAim;   // matching joints in the Mixamo skeleton (-1 if none)
	glm::mat3 corr;    // lines the rest bone up with the Mixamo rest bone
	glm::vec3 pos;     // current position
	glm::mat3 rot;     // current rotation (relative to the rest pose)
};

// One unrigged character: its mesh, texture, auto-made skeleton and skinning data.
struct Character
{
	std::string name;
	bool loaded = false;

	std::vector<glm::vec3> bindPos, bindNrm; // rest pose, as in the file
	std::vector<glm::vec3> pos, nrm;         // skinned, recomputed every frame
	std::vector<glm::vec2> uv;
	std::vector<unsigned int> indices;
	std::vector<Influence> influence;        // which bones move each vertex
	std::vector<glm::vec3> weightColor;      // to visualise the weights
	glm::vec3 lo, hi;                        // bounding box

	std::vector<unsigned char> pixels;       // base colour texture (RGBA)
	int texW = 0, texH = 0;
	GLuint texture = 0;

	std::vector<RJoint> rig;
	bool armMeasured[2] = { false, false };  // arm joints placed by fitArm (left, right)
	glm::mat4 fit = glm::mat4(1.0f);         // scales it to height 1, feet at y = 0

	float height() const { return hi.y - lo.y; }
	// Index of the rig joint with this name, or -1.
	int find(const std::string& n) const
	{
		for (int i = 0; i < (int)rig.size(); i++)
			if (rig[i].name == n)
				return i;
		return -1;
	}
};

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

// Computes the bounding box (lo, hi) of the triangles that are drawn.
void computeBounds(Character& c)
{
	c.lo = c.hi = c.bindPos[c.indices[0]];
	for (unsigned int i : c.indices)
	{
		c.lo = glm::min(c.lo, c.bindPos[i]);
		c.hi = glm::max(c.hi, c.bindPos[i]);
	}
}

// 0) A display stand is a slab at the bottom that is much deeper (z) than the
//    feet just above it. Remove every triangle that lies completely inside it.
void removeStand(Character& c)
{
	float H = c.height();
	auto depth = [&](float y0, float y1) {
		float mn = 1e9f, mx = -1e9f;
		for (const glm::vec3& p : c.bindPos)
			if (p.y >= y0 && p.y < y1) { mn = std::min(mn, p.z); mx = std::max(mx, p.z); }
		return mx > mn ? mx - mn : 0.0f;
	};
	float feet = depth(c.lo.y + 0.10f * H, c.lo.y + 0.12f * H);
	float step = 0.005f * H, standTop = c.lo.y;
	for (float y = c.lo.y; y < c.lo.y + 0.1f * H; y += step)
	{
		float d = depth(y, y + step);
		if (d > 1.6f * feet && d > 0.25f * H) standTop = y + step; // much deeper than the feet, and big
		else if (d > 0.0f) break;
	}
	if (standTop <= c.lo.y)
		return;

	std::vector<unsigned int> kept;
	for (size_t t = 0; t + 2 < c.indices.size(); t += 3)
	{
		unsigned int a = c.indices[t], b = c.indices[t + 1], d = c.indices[t + 2];
		if (c.bindPos[a].y < standTop && c.bindPos[b].y < standTop && c.bindPos[d].y < standTop)
			continue;
		kept.insert(kept.end(), { a, b, d });
	}
	std::cout << c.name << ": removed a display stand (" << (c.indices.size() - kept.size()) / 3 << " triangles)\n";
	c.indices = kept;
	computeBounds(c);
}

// Reads the mesh file: vertices, normals, UVs, triangles and the embedded
// base colour texture. Removes a display stand and computes `fit`.
bool loadCharacter(Character& c, const std::string& path)
{
	Assimp::Importer importer;
	const aiScene* scene = importer.ReadFile(path, aiProcess_Triangulate | aiProcess_PreTransformVertices |
	                                               aiProcess_GenSmoothNormals);
	if (!scene || scene->mNumMeshes == 0)
	{
		std::cout << "Could not load " << path << ": " << importer.GetErrorString() << "\n";
		return false;
	}

	for (unsigned int m = 0; m < scene->mNumMeshes; m++)
	{
		const aiMesh* mesh = scene->mMeshes[m];
		unsigned int base = (unsigned int)c.bindPos.size();
		for (unsigned int i = 0; i < mesh->mNumVertices; i++)
		{
			c.bindPos.push_back(glm::vec3(mesh->mVertices[i].x, mesh->mVertices[i].y, mesh->mVertices[i].z));
			c.bindNrm.push_back(mesh->mNormals ? glm::vec3(mesh->mNormals[i].x, mesh->mNormals[i].y, mesh->mNormals[i].z)
			                                   : glm::vec3(0, 1, 0));
			c.uv.push_back(mesh->mTextureCoords[0] ? glm::vec2(mesh->mTextureCoords[0][i].x, mesh->mTextureCoords[0][i].y)
			                                       : glm::vec2(0));
		}
		for (unsigned int f = 0; f < mesh->mNumFaces; f++)
			for (unsigned int k = 0; k < mesh->mFaces[f].mNumIndices; k++)
				c.indices.push_back(base + mesh->mFaces[f].mIndices[k]);
	}
	c.pos = c.bindPos;
	c.nrm = c.bindNrm;
	computeBounds(c);
	removeStand(c);

	// Base colour texture, embedded in the .glb ("*0" = embedded texture 0).
	// glTF's base colour is stored by Assimp as diffuse texture #1 (or #0).
	const aiMaterial* mat = scene->mMaterials[scene->mMeshes[0]->mMaterialIndex];
	aiString texPath;
	if (mat->GetTexture(aiTextureType_DIFFUSE, 1, &texPath) == AI_SUCCESS ||
	    mat->GetTexture(aiTextureType_DIFFUSE, 0, &texPath) == AI_SUCCESS)
	{
		int t = texPath.C_Str()[0] == '*' ? std::atoi(texPath.C_Str() + 1) : -1;
		if (t >= 0 && t < (int)scene->mNumTextures && scene->mTextures[t]->mHeight == 0)
		{
			const aiTexture* tex = scene->mTextures[t];
			int n;
			stbi_set_flip_vertically_on_load(true); // Assimp already flipped the UVs
			unsigned char* data = stbi_load_from_memory((const unsigned char*)tex->pcData, (int)tex->mWidth,
			                                            &c.texW, &c.texH, &n, 4);
			if (data)
			{
				c.pixels.assign(data, data + c.texW * c.texH * 4);
				stbi_image_free(data);
			}
		}
	}

	glm::vec3 mid = (c.lo + c.hi) * 0.5f;
	c.fit = glm::scale(glm::mat4(1.0f), glm::vec3(1.0f / c.height())) *
	        glm::translate(glm::mat4(1.0f), glm::vec3(-mid.x, -c.lo.y, -mid.z));

	std::cout << c.name << ": " << c.bindPos.size() << " vertices, " << c.indices.size() / 3
	          << " triangles, texture " << c.texW << "x" << c.texH << std::endl;
	return true;
}

// Sends the texture to OpenGL. Must be called once the OpenGL context exists.
void uploadTexture(Character& c)
{
	if (c.pixels.empty())
		return;
	glGenTextures(1, &c.texture);
	glBindTexture(GL_TEXTURE_2D, c.texture);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, c.texW, c.texH, 0, GL_RGBA, GL_UNSIGNED_BYTE, c.pixels.data());
	c.pixels.clear();
}

// ---------------------------------------------------------------------------
// 1) Auto-rig: template skeleton fitted to the mesh
// ---------------------------------------------------------------------------

// Template for a standing human with the arms hanging down (A-pose), facing +z.
// u = x / half width, v = height from the feet (0..1), w = z / half depth.
// Only the left side is listed; the right side is the mirror image.
struct TemplateJoint
{
	const char* name;
	const char* parent;
	float u, v, w;
};

const TemplateJoint humanTemplate[] = {
	{ "Hips",         "",             0.00f, 0.500f, 0.0f },
	{ "Spine",        "Hips",         0.00f, 0.600f, 0.0f },
	{ "Spine2",       "Spine",        0.00f, 0.720f, 0.0f },
	{ "Neck",         "Spine2",       0.00f, 0.840f, 0.0f },
	{ "Head",         "Neck",         0.00f, 0.880f, 0.0f },
	{ "LeftShoulder", "Spine2",       0.20f, 0.800f, 0.0f },
	{ "LeftArm",      "LeftShoulder", 0.48f, 0.780f, 0.0f },
	{ "LeftForeArm",  "LeftArm",      0.73f, 0.610f, 0.0f },
	{ "LeftHand",     "LeftForeArm",  0.90f, 0.475f, 0.0f },
	{ "LeftUpLeg",    "Hips",         0.25f, 0.470f, 0.0f },
	{ "LeftLeg",      "LeftUpLeg",    0.24f, 0.240f, 0.0f },
	{ "LeftFoot",     "LeftLeg",      0.24f, 0.040f, 0.0f },
	{ "LeftToeBase",  "LeftFoot",     0.24f, 0.010f, 0.7f },
};

// "LeftArm" -> "RightArm"; names without "Left" stay the same.
std::string mirrorName(const std::string& s)
{
	return s.compare(0, 4, "Left") == 0 ? "Right" + s.substr(4) : s;
}

// The mesh in a thin horizontal slice at height y, on one side of the centre
// line (side +1 = left / +x, -1 = right), split into separate pieces wherever
// there is a gap wider than 1.2% of the height. x0 / x1 are distances from the
// centre line, so the outermost piece is the last one.
struct SlicePiece
{
	float x0, x1, z0, z1;
	float x() const { return 0.5f * (x0 + x1); }
	float z() const { return 0.5f * (z0 + z1); }
};

// Returns the pieces of the slice at height y on one side (see above).
std::vector<SlicePiece> slicePieces(const Character& ch, float y, float side)
{
	float H = ch.height(), cx = (ch.lo.x + ch.hi.x) * 0.5f;
	std::vector<std::pair<float, float>> pts; // (distance from the centre line, z)
	for (const glm::vec3& p : ch.bindPos)
		if (std::fabs(p.y - y) < 0.005f * H && (p.x - cx) * side >= 0.0f)
			pts.push_back({ (p.x - cx) * side, p.z });
	std::sort(pts.begin(), pts.end());
	std::vector<SlicePiece> out;
	for (size_t i = 0; i < pts.size(); i++)
	{
		if (i == 0 || pts[i].first - pts[i - 1].first > 0.012f * H)
			out.push_back({ pts[i].first, pts[i].first, pts[i].second, pts[i].second });
		SlicePiece& s = out.back();
		s.x1 = pts[i].first;
		s.z0 = std::min(s.z0, pts[i].second);
		s.z1 = std::max(s.z1, pts[i].second);
	}
	return out;
}

// Legs: the hip joints sit a little above the crotch, and the knee halfway
// between the hip and the ankle (thigh and shin are about equally long).
void fitLegs(Character& ch)
{
	float H = ch.height(), cx = (ch.lo.x + ch.hi.x) * 0.5f;
	auto at = [&](float v) { return ch.lo.y + v * H; };

	// Crotch: going down, the first slice with nothing on the centre line, and
	// the next few below it empty too (a coarse mesh can have a slice or two
	// with no vertex near the centre line in the middle of the belly)
	auto empty = [&](float v) {
		for (const glm::vec3& p : ch.bindPos)
			if (std::fabs(p.y - at(v)) < 0.005f * H && std::fabs(p.x - cx) < 0.005f * H)
				return false;
		return true;
	};
	float crotchV = -1.0f;
	for (float v = 0.60f; v > 0.40f && crotchV < 0.0f; v -= 0.005f)
		if (empty(v) && empty(v - 0.01f) && empty(v - 0.02f) && empty(v - 0.03f))
			crotchV = v;
	if (crotchV < 0.0f)
		return; // legs touching all the way: keep the template

	float hipV = crotchV + 0.035f;
	float ankleV = (ch.rig[ch.find("LeftFoot")].bind.y - ch.lo.y) / H;
	float kneeV = 0.5f * (hipV + ankleV);
	for (RJoint& j : ch.rig)
	{
		if (j.name == "LeftUpLeg" || j.name == "RightUpLeg") j.bind.y = at(hipV);
		if (j.name == "LeftLeg" || j.name == "RightLeg")     j.bind.y = at(kneeV);
		if (j.name == "Hips") j.bind.y = std::max(j.bind.y, at(hipV + 0.02f));
		j.pos = j.bind;
	}
}

// Arm: follow the hanging arm in the mesh from the fingertip up to the
// armpit, then place the joints on it:
//   wrist    = the thinnest point just above the hand,
//   shoulder = inside the top of the shoulder, half the arm's thickness in,
//   elbow    = 56% of the way from shoulder to wrist (upper arm : forearm is
//              about 0.186 : 0.146 of the body height, Winter's tables).
// Returns false (template kept) if the arm cannot be followed.
bool fitArm(Character& ch, int sideIndex, glm::vec3& fingertip)
{
	float H = ch.height(), cx = (ch.lo.x + ch.hi.x) * 0.5f;
	float side = sideIndex == 0 ? 1.0f : -1.0f;
	auto at = [&](float v) { return ch.lo.y + v * H; };
	const float step = 0.005f;

	// 1) Fingertip: going up, the first slice with a piece well away from the body
	float v = 0.30f;
	for (; v < 0.65f; v += step)
	{
		std::vector<SlicePiece> s = slicePieces(ch, at(v), side);
		if (s.size() >= 2 && s.back().x0 > 0.12f * H)
			break;
	}
	if (v >= 0.65f)
		return false;

	// 2) Follow the outermost piece up while it stays separate from the body
	struct ArmSlice { float y, x, z, width; };
	std::vector<ArmSlice> arm; // from the fingertip up to the armpit
	for (; v < 0.85f; v += step)
	{
		std::vector<SlicePiece> s = slicePieces(ch, at(v), side);
		if (s.size() < 2 || (!arm.empty() && std::fabs(s.back().x() - arm.back().x) > 0.03f * H))
			break;
		arm.push_back({ at(v), s.back().x(), s.back().z(), s.back().x1 - s.back().x0 });
	}
	if (arm.size() < 20)
		return false;
	float tipY = arm.front().y, pitY = arm.back().y;

	// 3) Wrist: the thinnest slice 6..16% of the height above the fingertip
	int wrist = -1;
	for (int i = 0; i < (int)arm.size(); i++)
		if (arm[i].y >= tipY + 0.06f * H && arm[i].y <= tipY + 0.16f * H && arm[i].y < pitY - 0.05f * H &&
		    (wrist < 0 || arm[i].width < arm[wrist].width))
			wrist = i;
	if (wrist < 0)
		return false;

	// 4) Shoulder joint. Arm thickness from just below the armpit.
	float w = 0.0f;
	int n = 0;
	for (const ArmSlice& s : arm)
		if (s.y < pitY - 0.02f * H && s.y > pitY - 0.06f * H) { w += s.width; n++; }
	w = glm::clamp(n ? w / n : 0.045f * H, 0.03f * H, 0.06f * H);
	float edge = 0.0f; // outer edge of the shoulder
	for (const SlicePiece& s : slicePieces(ch, pitY + 0.06f * H, side))
		edge = std::max(edge, s.x1);
	float jx = edge - 0.6f * w;
	float topY = -1e9f; // top of the shoulder above the joint
	for (const glm::vec3& p : ch.bindPos)
		if ((p.x - cx) * side > 0.0f && std::fabs((p.x - cx) * side - jx) < 0.01f * H && p.y < at(0.9f))
			topY = std::max(topY, p.y);
	float jy = glm::clamp(topY - 0.7f * w, pitY + 0.03f * H, pitY + 0.08f * H);
	glm::vec3 shoulder(cx + side * jx, jy, arm.back().z);

	// 5) Elbow: along the arm's centre line, from the shoulder joint to the wrist
	std::vector<glm::vec3> line = { shoulder };
	for (int i = (int)arm.size() - 1; i >= wrist; i--)
		line.push_back(glm::vec3(cx + side * arm[i].x, arm[i].y, arm[i].z));
	float length = 0.0f;
	for (size_t i = 1; i < line.size(); i++)
		length += glm::distance(line[i - 1], line[i]);
	glm::vec3 elbow = line.back();
	float togo = 0.56f * length;
	for (size_t i = 1; i < line.size(); i++)
	{
		float d = glm::distance(line[i - 1], line[i]);
		if (d >= togo && d > 0.0f) { elbow = glm::mix(line[i - 1], line[i], togo / d); break; }
		togo -= d;
	}

	const char* names[2][3] = { { "LeftArm", "LeftForeArm", "LeftHand" }, { "RightArm", "RightForeArm", "RightHand" } };
	glm::vec3 placed[3] = { shoulder, elbow, glm::vec3(cx + side * arm[wrist].x, arm[wrist].y, arm[wrist].z) };
	for (int k = 0; k < 3; k++)
	{
		RJoint& j = ch.rig[ch.find(names[sideIndex][k])];
		j.bind = j.pos = placed[k];
	}
	fingertip = glm::vec3(cx + side * arm.front().x, tipY - 0.005f * H, arm.front().z);
	return true;
}

// Builds the character's skeleton: places the template, measures the legs and
// arms (female), centres each joint inside the mesh and sets each bone's end.
void buildRig(Character& ch)
{
	glm::vec3 lo = ch.lo, hi = ch.hi;
	glm::vec3 c = (lo + hi) * 0.5f;
	glm::vec3 half = (hi - lo) * 0.5f;
	float H = ch.height();

	// a) Place the template. Left side first, then the mirrored right side
	//    (parents are always listed before their children).
	for (int side = 0; side < 2; side++)
		for (const TemplateJoint& t : humanTemplate)
		{
			bool lateral = t.u != 0.0f;
			if (side == 1 && !lateral)
				continue; // centre joints only once
			float sign = side == 1 ? -1.0f : 1.0f;
			RJoint j;
			j.name = side == 1 ? mirrorName(t.name) : std::string(t.name);
			j.parent = ch.find(side == 1 ? mirrorName(t.parent) : std::string(t.parent));
			// The model faces +z, so its left side is +x.
			j.bind = glm::vec3(c.x + sign * t.u * half.x, lo.y + t.v * H, c.z + t.w * half.z);
			j.hasAim = false;
			j.aim = j.bind;
			j.src = j.srcAim = -1;
			j.corr = j.rot = glm::mat3(1.0f);
			j.pos = j.bind;
			ch.rig.push_back(j);
		}

	// a2) Measure the body instead of trusting the template's proportions
	//     (female only: the male keeps the template rig)
	bool measure = ch.name == "female";
	if (measure)
		fitLegs(ch);
	glm::vec3 fingertip[2];
	bool* armFitted = ch.armMeasured;
	armFitted[0] = measure && fitArm(ch, 0, fingertip[0]);
	armFitted[1] = measure && fitArm(ch, 1, fingertip[1]);

	// b) Refine: move each joint to the centre of the mesh slice around it
	//    (vertices less than 3% of the height above/below it, near it).
	for (RJoint& j : ch.rig)
	{
		if (j.name.find("Shoulder") != std::string::npos || j.name.find("ToeBase") != std::string::npos)
			continue; // the collar bone is inside the body, the toe is the tip of the foot
		bool leftArm = j.name == "LeftArm" || j.name == "LeftForeArm" || j.name == "LeftHand";
		bool rightArm = j.name == "RightArm" || j.name == "RightForeArm" || j.name == "RightHand";
		if ((leftArm && armFitted[0]) || (rightArm && armFitted[1]))
			continue; // already placed inside the arm by fitArm
		bool lateral = std::fabs(j.bind.x - c.x) > 0.01f * half.x;
		bool zOnly = j.name == "LeftArm" || j.name == "RightArm"; // the shoulder slice also cuts the chest
		glm::vec3 mn(1e9f), mx(-1e9f);
		int count = 0;
		for (unsigned int i : ch.indices)
		{
			const glm::vec3& p = ch.bindPos[i];
			if (std::fabs(p.y - j.bind.y) > 0.03f * H) continue;
			if (std::fabs(p.x - j.bind.x) > 0.2f * half.x) continue;
			if (lateral && (p.x - c.x) * (j.bind.x - c.x) < 0.0f) continue;
			mn = glm::min(mn, p);
			mx = glm::max(mx, p);
			count++;
		}
		if (count < 10)
			continue;
		if (lateral && !zOnly)
			j.bind.x = (mn.x + mx.x) * 0.5f;
		j.bind.z = (mn.z + mx.z) * 0.5f;
		j.pos = j.bind;
	}

	// c) Each joint's bone points to its first child. The hands continue the
	//    forearm (to the fingertips) and the head points up.
	for (int i = (int)ch.rig.size() - 1; i >= 0; i--)
		if (ch.rig[i].parent >= 0)
		{
			RJoint& p = ch.rig[ch.rig[i].parent];
			p.hasAim = true;
			p.aim = ch.rig[i].bind; // ends on the first child (we loop backwards)
		}
	for (RJoint& j : ch.rig)
	{
		if (j.name.find("Hand") != std::string::npos)
		{
			j.hasAim = true;
			j.aim = j.bind + glm::normalize(j.bind - ch.rig[j.parent].bind) * (0.07f * H);
		}
		if (j.name == "Head")
		{
			j.hasAim = true;
			j.aim = j.bind + glm::vec3(0.0f, 0.1f * H, 0.0f);
		}
	}

	// The hand bone ends at the measured fingertip
	for (int s = 0; s < 2; s++)
		if (armFitted[s])
			ch.rig[ch.find(s == 0 ? "LeftHand" : "RightHand")].aim = fingertip[s];

	std::cout << ch.name << " auto-rig: " << ch.rig.size() << " joints\n";
	for (const RJoint& j : ch.rig)
		if (j.name.compare(0, 4, "Left") == 0 || j.name == "Hips")
			std::cout << "  " << j.name << " at " << (j.bind.y - lo.y) / H << " of the height\n";
}

// ---------------------------------------------------------------------------
// 2) Skin weights: closest bones of the vertex's own body region
// ---------------------------------------------------------------------------

// Distance from point p to the bone segment bind -> aim (or to the joint, if
// the bone has no end).
float distanceToBone(const glm::vec3& p, const RJoint& j)
{
	if (!j.hasAim)
		return glm::distance(p, j.bind);
	glm::vec3 ab = j.aim - j.bind;
	float t = glm::clamp(glm::dot(p - j.bind, ab) / glm::dot(ab, ab), 0.0f, 1.0f);
	return glm::distance(p, j.bind + t * ab);
}

// A colour per joint, used to show the skin weights.
glm::vec3 jointColor(int i)
{
	static const glm::vec3 palette[] = {
		{ 0.90f, 0.30f, 0.30f }, { 0.30f, 0.80f, 0.40f }, { 0.30f, 0.50f, 0.95f }, { 0.95f, 0.80f, 0.20f },
		{ 0.80f, 0.40f, 0.90f }, { 0.20f, 0.85f, 0.85f }, { 0.95f, 0.55f, 0.20f }, { 0.60f, 0.60f, 0.60f },
		{ 0.55f, 0.35f, 0.20f },
	};
	return palette[i % 9];
}

// Computes up to 4 bone weights for every vertex (steps a..g below).
void computeWeights(Character& ch)
{
	float H = ch.height();
	float cx = (ch.lo.x + ch.hi.x) * 0.5f;
	float halfW = (ch.hi.x - ch.lo.x) * 0.5f;

	auto ids = [&](std::initializer_list<const char*> names) {
		std::vector<int> v;
		for (const char* n : names)
			if (ch.find(n) >= 0)
				v.push_back(ch.find(n));
		return v;
	};
	std::vector<int> torso = ids({ "Hips", "Spine", "Spine2", "Neck", "Head" });
	std::vector<int> arm[2] = { ids({ "LeftArm", "LeftForeArm", "LeftHand" }),
	                            ids({ "RightArm", "RightForeArm", "RightHand" }) };
	std::vector<int> shoulder[2] = { ids({ "Spine2", "LeftShoulder", "LeftArm" }),
	                                 ids({ "Spine2", "RightShoulder", "RightArm" }) };
	std::vector<int> chest[2] = { ids({ "Spine", "Spine2", "Neck", "LeftShoulder" }),
	                              ids({ "Spine", "Spine2", "Neck", "RightShoulder" }) };
	std::vector<int> leg[2] = { ids({ "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase" }),
	                            ids({ "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase" }) };
	std::vector<int> hip[2] = { ids({ "Hips", "LeftUpLeg" }), ids({ "Hips", "RightUpLeg" }) };
	std::vector<int> pelvis = ids({ "Hips" });

	const RJoint& hips = ch.rig[ch.find("Hips")];
	const RJoint& neck = ch.rig[ch.find("Neck")];
	float armX = std::fabs(ch.rig[ch.find("LeftArm")].bind.x - cx);
	float hipX = std::fabs(ch.rig[ch.find("LeftUpLeg")].bind.x - cx);

	// a) Gap between torso and arm at every height (scanlines), per side.
	//    The arm's centre line at each height comes from the fitted arm bones;
	//    the gap must lie between the torso and that line (a gap further out
	//    is just sparse vertices inside the arm, not the armpit gap).
	const int N = 200;
	float slabH = H / N;
	auto slabOf = [&](float y) { return glm::clamp((int)((y - ch.lo.y) / slabH), 0, N - 1); };
	std::vector<float> xs[2][N];
	for (unsigned int i : ch.indices)
	{
		const glm::vec3& p = ch.bindPos[i];
		xs[p.x >= cx ? 0 : 1][slabOf(p.y)].push_back(std::fabs(p.x - cx));
	}
	const char* armNames[2][3] = { { "LeftArm", "LeftForeArm", "LeftHand" }, { "RightArm", "RightForeArm", "RightHand" } };
	float handTipY[2];
	auto armCentre = [&](int s, float y) { // |x| of the arm's centre line at height y, -1 if no arm there
		const RJoint& hand = ch.rig[ch.find(armNames[s][2])];
		glm::vec3 pts[4] = { ch.rig[ch.find(armNames[s][0])].bind, ch.rig[ch.find(armNames[s][1])].bind, hand.bind, hand.aim };
		for (int i = 0; i < 3; i++)
			if (y <= pts[i].y && y >= pts[i + 1].y && pts[i].y > pts[i + 1].y)
			{
				float t = (pts[i].y - y) / (pts[i].y - pts[i + 1].y);
				return std::fabs(glm::mix(pts[i].x, pts[i + 1].x, t) - cx);
			}
		return -1.0f;
	};
	std::vector<float> gap[2] = { std::vector<float>(N, -1.0f), std::vector<float>(N, -1.0f) };
	float armpitY[2] = { ch.lo.y, ch.lo.y };
	for (int s = 0; s < 2; s++)
	{
		// The fingers can reach a bit below the end of the hand bone (only just,
		// when the bone ends on the measured fingertip)
		handTipY[s] = ch.rig[ch.find(armNames[s][2])].aim.y - (ch.armMeasured[s] ? 0.01f : 0.05f) * H;
		for (int k = 0; k < N; k++)
		{
			float y = ch.lo.y + (k + 0.5f) * slabH;
			float centre = armCentre(s, y);
			if (centre < 0.0f)
				continue;
			std::vector<float>& v = xs[s][k];
			std::sort(v.begin(), v.end());
			// The outermost empty gap inside the arm's centre line, and close to the
			// arm (sparse spots inside the torso also look like small gaps).
			// With a measured arm, the arm side of the gap must also be near the
			// arm's centre line, or a sparse spot inside the thigh next to the
			// hand would be taken for the gap.
			float minArmSide = ch.armMeasured[s] ? 0.7f * centre : 0.0f;
			for (size_t i = 1; i < v.size(); i++)
				if (v[i] + v[i - 1] > 0.9f * centre && v[i] < centre && v[i] > minArmSide && v[i] - v[i - 1] > 0.01f * H)
					gap[s][k] = (v[i] + v[i - 1]) * 0.5f;
			if (gap[s][k] > 0.0f)
				armpitY[s] = std::max(armpitY[s], y + 0.5f * slabH);
		}
		// A slice along the arm with no gap found (too few vertices there)
		// takes the gap of the nearest slice that has one.
		std::vector<float> filled = gap[s];
		for (int k = 0; k < N; k++)
		{
			float y = ch.lo.y + (k + 0.5f) * slabH;
			if (gap[s][k] > 0.0f || y < handTipY[s] || y > armpitY[s])
				continue;
			for (int d = 1; d < N; d++)
			{
				if (k - d >= 0 && gap[s][k - d] > 0.0f) { filled[k] = gap[s][k - d]; break; }
				if (k + d < N && gap[s][k + d] > 0.0f) { filled[k] = gap[s][k + d]; break; }
			}
		}
		gap[s] = filled;
	}

	// b) Crotch: going down from the hips, the first slice with nothing in the middle.
	float crotchY = hips.bind.y - 0.05f * H;
	for (float y = hips.bind.y; y > hips.bind.y - 0.15f * H; y -= slabH)
	{
		bool middle = false;
		for (float x : xs[0][slabOf(y)]) if (x < 0.015f * halfW) { middle = true; break; }
		for (float x : xs[1][slabOf(y)]) if (x < 0.015f * halfW) { middle = true; break; }
		if (!middle) { crotchY = y; break; }
	}

	std::cout << ch.name << " skin regions: armpits at y = " << armpitY[0] << " / " << armpitY[1]
	          << ", crotch at y = " << crotchY << ", hands end at y = " << handTipY[0] << std::endl;

	// c) Region of every vertex
	enum { TORSO, ARM, SHOULDER = ARM + 2, CHEST = SHOULDER + 2, LEG = CHEST + 2, HIP = LEG + 2, PELVIS = HIP + 2 };
	const std::vector<int>* regionBones[] = { &torso, &arm[0], &arm[1], &shoulder[0], &shoulder[1], &chest[0], &chest[1],
	                                          &leg[0], &leg[1], &hip[0], &hip[1], &pelvis };
	const int R = 12;
	size_t nv = ch.bindPos.size();
	std::vector<int> region(nv, TORSO);
	for (size_t v = 0; v < nv; v++)
	{
		const glm::vec3& p = ch.bindPos[v];
		int side = p.x >= cx ? 0 : 1;
		float ax = std::fabs(p.x - cx);
		float g = gap[side][slabOf(p.y)];
		if (p.y <= armpitY[side] && p.y >= handTipY[side] && g > 0.0f && ax > g)
			region[v] = ARM + side;                                         // hanging arm, beside the body
		else if (p.y > armpitY[side] && p.y < neck.bind.y)
			region[v] = (ax > 0.7f * armX ? SHOULDER : CHEST) + side;       // shoulder: blend torso and arm
		else if (p.y < crotchY - 0.06f * H)
			region[v] = LEG + side;                                         // well below the crotch: legs only
		else if (p.y < hips.bind.y + 0.04f * H)
			region[v] = HIP + side;                                         // hips: blend pelvis and thigh
	}

	// d) Clean-up on the mesh surface: a vertex whose region disagrees with
	//    most of its neighbours (a stray arm vertex on the waist, say) takes
	//    the neighbours' region. Vertices at the same position (texture seams)
	//    are treated as one.
	std::vector<int> weld(nv);
	std::vector<std::set<int>> nbr;
	{
		std::map<std::tuple<long, long, long>, int> ids;
		float q = 1e-5f * H;
		for (size_t v = 0; v < nv; v++)
		{
			const glm::vec3& p = ch.bindPos[v];
			auto key = std::make_tuple(std::lround(p.x / q), std::lround(p.y / q), std::lround(p.z / q));
			weld[v] = ids.emplace(key, (int)ids.size()).first->second;
		}
		nbr.resize(ids.size());
		for (size_t t = 0; t + 2 < ch.indices.size(); t += 3)
			for (int a = 0; a < 3; a++)
			{
				int u = weld[ch.indices[t + a]], w = weld[ch.indices[t + (a + 1) % 3]];
				nbr[u].insert(w);
				nbr[w].insert(u);
			}
		std::vector<int> wr(ids.size(), TORSO);
		for (size_t v = 0; v < nv; v++)
			wr[weld[v]] = region[v];
		for (int iter = 0; iter < 3; iter++)
		{
			std::vector<int> next = wr;
			for (size_t u = 0; u < nbr.size(); u++)
			{
				int count[R] = { 0 }, total = 0;
				for (int w : nbr[u]) { count[wr[w]]++; total++; }
				if (total == 0 || count[wr[u]] * 3 >= total)
					continue; // agrees with at least a third of its neighbours
				next[u] = (int)(std::max_element(count, count + R) - count);
			}
			wr = next;
		}
		for (size_t v = 0; v < nv; v++)
			region[v] = wr[weld[v]];
	}

	// e) The two closest bones of the vertex's region
	int J = (int)ch.rig.size();
	std::vector<float> W(nbr.size() * J, 0.0f); // dense weights per welded vertex
	ch.influence.resize(nv);
	ch.weightColor.resize(nv);
	for (size_t v = 0; v < nv; v++)
	{
		const glm::vec3& p = ch.bindPos[v];
		const std::vector<int>* cand = regionBones[region[v]];

		int best[2] = { (*cand)[0], (*cand)[0] };
		float bd[2] = { 1e9f, 1e9f };
		for (int j : *cand)
		{
			float d = distanceToBone(p, ch.rig[j]);
			if (d < bd[0]) { best[1] = best[0]; bd[1] = bd[0]; best[0] = j; bd[0] = d; }
			else if (d < bd[1]) { best[1] = j; bd[1] = d; }
		}
		float eps = 0.005f * H;
		float w0 = 1.0f / std::pow(bd[0] + eps, 4.0f);
		float w1 = bd[1] < 1e8f ? 1.0f / std::pow(bd[1] + eps, 4.0f) : 0.0f;
		Influence& inf = ch.influence[v];
		inf.joint[0] = best[0];
		inf.joint[1] = best[1];
		inf.weight[0] = w0 / (w0 + w1);
		inf.weight[1] = w1 / (w0 + w1);

		// Shoulder: split between the arm and the chest by how far out the
		// vertex is (a smooth ramp), not by distance to the bones. Distance
		// splits the shoulder cap between three bones and tears it open
		// when the arm swings far.
		// Hips: the thigh's share grows smoothly from the hip joint down to a
		// bit below the crotch, and stays small near the centre line, so the
		// belly and the buttocks are not pushed out when the leg swings.
		if (region[v] == HIP || region[v] == HIP + 1)
		{
			int side = region[v] - HIP;
			float upLegY = ch.rig[ch.find(side == 0 ? "LeftUpLeg" : "RightUpLeg")].bind.y;
			float t = glm::smoothstep(upLegY + 0.02f * H, crotchY - 0.06f * H, p.y) *
			          glm::smoothstep(0.1f * hipX, 0.6f * hipX, std::fabs(p.x - cx));
			inf.joint[0] = ch.find(side == 0 ? "LeftUpLeg" : "RightUpLeg");
			inf.joint[1] = ch.find("Hips");
			inf.weight[0] = t;
			inf.weight[1] = 1.0f - t;
		}
		if (region[v] == SHOULDER || region[v] == SHOULDER + 1)
		{
			int side = region[v] - SHOULDER;
			float t = glm::smoothstep(0.7f * armX, 1.15f * armX, std::fabs(p.x - cx));
			inf.joint[0] = ch.find(side == 0 ? "LeftArm" : "RightArm");
			inf.joint[1] = ch.find("Spine2");
			inf.weight[0] = t;
			inf.weight[1] = 1.0f - t;
		}
		float* wv = &W[weld[v] * J];
		std::fill(wv, wv + J, 0.0f);
		wv[inf.joint[0]] += inf.weight[0];
		wv[inf.joint[1]] += inf.weight[1];
	}

	// f) Smooth the weights over the mesh surface: each vertex moves halfway
	//    to the average of its neighbours, a few times. This removes the hard
	//    steps where two regions meet (shoulder, armpit, hip), which would tear
	//    the skin. It follows mesh edges only, so nothing leaks across the gap
	//    between an arm and the body.
	for (int iter = 0; iter < 6; iter++)
	{
		std::vector<float> next(W.size(), 0.0f);
		for (size_t u = 0; u < nbr.size(); u++)
		{
			float* out = &next[u * J];
			const float* own = &W[u * J];
			if (nbr[u].empty()) { std::copy(own, own + J, out); continue; }
			for (int w : nbr[u])
				for (int j = 0; j < J; j++)
					out[j] += W[w * J + j];
			for (int j = 0; j < J; j++)
				out[j] = 0.5f * own[j] + 0.5f * out[j] / nbr[u].size();
		}
		W = next;
	}

	// g) Keep the 4 biggest weights of every vertex, normalised
	for (size_t v = 0; v < nv; v++)
	{
		const float* wv = &W[weld[v] * J];
		Influence& inf = ch.influence[v];
		for (int k = 0; k < 4; k++) { inf.joint[k] = 0; inf.weight[k] = 0.0f; }
		for (int j = 0; j < J; j++)
		{
			int k = 4;
			while (k > 0 && wv[j] > inf.weight[k - 1]) k--;
			if (k == 4) continue;
			for (int m = 3; m > k; m--) { inf.joint[m] = inf.joint[m - 1]; inf.weight[m] = inf.weight[m - 1]; }
			inf.joint[k] = j;
			inf.weight[k] = wv[j];
		}
		float sum = inf.weight[0] + inf.weight[1] + inf.weight[2] + inf.weight[3];
		glm::vec3 col(0.0f);
		for (int k = 0; k < 4; k++)
		{
			inf.weight[k] /= sum;
			col += inf.weight[k] * jointColor(inf.joint[k]);
		}
		ch.weightColor[v] = col;
	}
}

// ---------------------------------------------------------------------------
// 3) Retargeting: Mixamo skeleton pose -> character skeleton pose
// ---------------------------------------------------------------------------

std::vector<glm::mat3> srcBindRot; // Mixamo rest pose, rotation part of each global matrix
std::vector<glm::vec3> srcBindPos;
glm::mat3 toSrc(1.0f), toChar(1.0f); // character frame <-> Mixamo model frame
int srcRoot = -1;

// The rotation part of a matrix, with the scale removed.
glm::mat3 rotationPart(const glm::mat4& m)
{
	glm::mat3 r(m);
	for (int c = 0; c < 3; c++)
		r[c] = glm::normalize(r[c]);
	return r;
}

// Stores the Mixamo rest pose and the turn between the two model frames.
// Call once, while the Mixamo skeleton is still in its rest pose.
void setupSourceRestPose()
{
	for (int i = 0; i < (int)joints.size(); i++)
	{
		srcBindRot.push_back(rotationPart(joints[i].global));
		srcBindPos.push_back(jointPosition(i));
	}
	// The characters face +z; the Mixamo skeleton faces fwdDir.
	if (glm::dot(fwdDir, glm::vec3(0, 0, 1)) < -0.99f)
		toSrc = glm::mat3(glm::rotate(glm::mat4(1.0f), 3.14159265f, glm::vec3(0, 1, 0)));
	else
		toSrc = glm::mat3(rotationBetween(glm::vec3(0, 0, 1), fwdDir));
	toChar = glm::transpose(toSrc);
	srcRoot = findJoint("Hips");
}

// Matches every character joint to its Mixamo joint and computes the
// correction that lines the two rest bones up.
void setupRetarget(Character& ch)
{
	for (int r = 0; r < (int)ch.rig.size(); r++)
	{
		RJoint& j = ch.rig[r];
		j.src = findJoint(j.name);
		if (j.src < 0 || !j.hasAim)
			continue;
		// The joint the bone points to, in the Mixamo skeleton
		std::string aimName;
		for (int k = r + 1; k < (int)ch.rig.size() && aimName.empty(); k++)
			if (ch.rig[k].parent == r)
				aimName = ch.rig[k].name;
		if (aimName.empty() && j.name.find("Hand") != std::string::npos)
			aimName = j.name.find("Left") == 0 ? "LeftHandMiddle1" : "RightHandMiddle1";
		j.srcAim = findJoint(aimName);
		if (j.srcAim < 0)
			continue; // e.g. the head: no correction needed
		glm::vec3 meshDir = j.aim - j.bind;
		glm::vec3 srcDir = toChar * (srcBindPos[j.srcAim] - srcBindPos[j.src]);
		j.corr = glm::mat3(rotationBetween(meshDir, srcDir));
	}
}

// Copies the current Mixamo pose onto the character's skeleton.
void retarget(Character& ch)
{
	float scale = ch.height() / modelHeight;
	for (RJoint& j : ch.rig)
	{
		// Rotation: the change of the Mixamo bone since its rest pose, in the
		// character's space, applied after the rest-pose correction.
		if (j.src >= 0)
		{
			glm::mat3 change = rotationPart(joints[j.src].global) * glm::transpose(srcBindRot[j.src]);
			j.rot = toChar * change * toSrc * j.corr;
		}
		else
			j.rot = j.parent >= 0 ? ch.rig[j.parent].rot : glm::mat3(1.0f);

		// Position: the root follows the Mixamo hips (scaled), the rest hang from their parent.
		if (j.parent < 0)
			j.pos = j.bind + (srcRoot >= 0 ? toChar * (jointPosition(srcRoot) - srcBindPos[srcRoot]) * scale : glm::vec3(0));
		else
		{
			const RJoint& p = ch.rig[j.parent];
			j.pos = p.pos + p.rot * (j.bind - p.bind);
		}
	}
}

// ---------------------------------------------------------------------------
// 4) Linear Blend Skinning
// ---------------------------------------------------------------------------

// Moves every vertex and normal with its bones: v' = sum_i w_i * M_i * v.
void skin(Character& ch)
{
	for (size_t v = 0; v < ch.bindPos.size(); v++)
	{
		const Influence& inf = ch.influence[v];
		glm::vec3 p(0.0f), n(0.0f);
		for (int k = 0; k < 4; k++)
		{
			if (inf.weight[k] <= 0.0f)
				continue;
			const RJoint& j = ch.rig[inf.joint[k]];
			// M = T(pos) * R * T(-bind): undo the rest position, rotate, move to the new position
			p += inf.weight[k] * (j.pos + j.rot * (ch.bindPos[v] - j.bind));
			n += inf.weight[k] * (j.rot * ch.bindNrm[v]);
		}
		ch.pos[v] = p;
		ch.nrm[v] = n;
	}
}

// Loads a character and runs the whole pipeline: rig, weights, retarget set-up.
bool setupCharacter(Character& ch, const std::string& name, const std::string& path)
{
	ch.name = name;
	if (!loadCharacter(ch, path))
		return false;
	buildRig(ch);
	computeWeights(ch);
	setupRetarget(ch);
	ch.loaded = true;
	return true;
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

// Draws the skinned mesh, lit, with its texture or with the weight colours.
void drawCharacter(const Character& ch, bool showWeights)
{
	glEnable(GL_LIGHTING);
	glEnable(GL_LIGHT0);
	glEnable(GL_NORMALIZE);
	glEnable(GL_COLOR_MATERIAL);
	glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE);

	glEnableClientState(GL_VERTEX_ARRAY);
	glEnableClientState(GL_NORMAL_ARRAY);
	glVertexPointer(3, GL_FLOAT, 0, ch.pos.data());
	glNormalPointer(GL_FLOAT, 0, ch.nrm.data());

	if (showWeights)
	{
		glEnableClientState(GL_COLOR_ARRAY);
		glColorPointer(3, GL_FLOAT, 0, ch.weightColor.data());
	}
	else if (ch.texture)
	{
		glColor3f(1.0f, 1.0f, 1.0f);
		glEnable(GL_TEXTURE_2D);
		glBindTexture(GL_TEXTURE_2D, ch.texture);
		glEnableClientState(GL_TEXTURE_COORD_ARRAY);
		glTexCoordPointer(2, GL_FLOAT, 0, ch.uv.data());
	}
	else
		glColor3f(0.75f, 0.72f, 0.70f);

	glDrawElements(GL_TRIANGLES, (GLsizei)ch.indices.size(), GL_UNSIGNED_INT, ch.indices.data());

	glDisableClientState(GL_VERTEX_ARRAY);
	glDisableClientState(GL_NORMAL_ARRAY);
	glDisableClientState(GL_COLOR_ARRAY);
	glDisableClientState(GL_TEXTURE_COORD_ARRAY);
	glDisable(GL_TEXTURE_2D);
	glDisable(GL_LIGHTING);
	glDisable(GL_COLOR_MATERIAL);
}

// The character's own skeleton, drawn on top of the mesh.
void drawRig(const Character& ch)
{
	glDisable(GL_DEPTH_TEST);
	glLineWidth(3.0f);
	glColor3f(0.3f, 1.0f, 0.4f);
	glBegin(GL_LINES);
	for (const RJoint& j : ch.rig)
		if (j.parent >= 0)
		{
			glVertex3fv(glm::value_ptr(ch.rig[j.parent].pos));
			glVertex3fv(glm::value_ptr(j.pos));
		}
	glEnd();
	glPointSize(8.0f);
	glColor3f(1.0f, 0.3f, 0.3f);
	glBegin(GL_POINTS);
	for (const RJoint& j : ch.rig)
		glVertex3fv(glm::value_ptr(j.pos));
	glEnd();
	glEnable(GL_DEPTH_TEST);
}
