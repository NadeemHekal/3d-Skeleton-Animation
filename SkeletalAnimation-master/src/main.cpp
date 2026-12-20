// Skeleton viewer + animation player + real-time Inverse Kinematics (FABRIK).
//
// Loads a rigged character with Assimp and draws ONLY its skeleton:
// white lines for bones, red dots for joints. It plays the predefined Mixamo
// clips and, on top of them, lets the user grab a hand or a foot and pull it
// toward a target with Inverse Kinematics.
//
// Limitation addressed (see the research-paper evaluation):
//   Puppeteer (NeurIPS 2025) and AnimaX (SIGGRAPH Asia 2025) can create new
//   motion, but only with large training datasets (59,400 rigged models),
//   video-diffusion models and offline optimisation. A plain skeleton viewer
//   can only replay fixed clips. Here new motion is produced in real time,
//   with no training data, by an iterative IK solver (FABRIK) layered on top
//   of the clips. AnimaX itself uses IK as its last step (2D poses -> 3D
//   joints); we keep that step and drop the heavy generative part.
//
// It also follows the hierarchy idea of the GPU paper (Pan, 2025):
// joints are stored in a flat array where every parent comes before its
// children, so local -> global is one simple loop instead of a recursion.
//
// Uses old-style OpenGL (glBegin/glEnd), no shaders.
//
// Controls:
//   Left/Right arrows = orbit      Up/Down arrows = zoom      Esc = quit
//   0 = bind pose   1..6 = animation clips   7 = run   8 = dance
//   P = pause / resume  (male/female styles: see genderStyles)
//   F = IK on/off   Tab = next limb   R = put the target back on the limb
//   A/D, Q/E, W/S = move the IK target along x, y, z
//   G = female / male character
//   M = view: mesh / mesh + bones / skin weights / Mixamo skeleton
//   H = show / hide the control panel (everything above is also on the panel)
//   Mouse: drag = orbit, wheel = zoom

#include <GLFW/glfw3.h> // also includes the system's <GL/gl.h>

#include <assimp/Importer.hpp>
#include <assimp/scene.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>

// Nuklear GUI (the control panel); the library itself is compiled in nuklear_impl.c
#include "nuklear_config.h"
#include "nuklear.h" // has its own extern "C"
extern "C" {
#include "nuklear_glfw_gl2.h"
}

#include <cmath>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// The skeleton
// ---------------------------------------------------------------------------

// One joint. A "bone" is just the line between a joint and its parent joint.
struct Joint
{
	std::string name;
	int parent;          // index of the parent joint in `joints`, -1 for the root
	glm::mat4 pre;       // transforms of non-bone nodes between the parent joint and this one
	glm::mat4 bindLocal; // rest-pose transform relative to the parent (read from the file)
	glm::mat4 local;     // current transform relative to the parent (animation + IK)
	glm::mat4 global;    // transform in model space = parent.global * pre * local
};

std::vector<Joint> joints; // parents always come before their children

// Assimp matrices are row-major, glm matrices are column-major: transpose.
glm::mat4 toGlm(const aiMatrix4x4& m)
{
	return glm::transpose(glm::make_mat4(&m.a1));
}

// The joint's position is the translation part (4th column) of its global matrix.
glm::vec3 jointPosition(int i)
{
	return glm::vec3(joints[i].global[3]);
}

int findJoint(const std::string& name)
{
	for (int i = 0; i < (int)joints.size(); i++)
		if (joints[i].name == name)
			return i;
	return -1;
}

// Forward kinematics: local -> global for every joint.
// Because the array is in parent-before-child order, one loop is enough.
void updateGlobals()
{
	for (Joint& j : joints)
	{
		glm::mat4 parentGlobal = j.parent < 0 ? glm::mat4(1.0f) : joints[j.parent].global;
		j.global = parentGlobal * j.pre * j.local;
	}
}

// Walk Assimp's node tree. Only nodes that are real bones (they move mesh
// vertices) become joints; the transforms of the other nodes in between are
// collected in `accum` and stored as the joint's `pre` matrix.
void buildSkeleton(const aiNode* node, const std::set<std::string>& boneNames,
                   int parentJoint, const glm::mat4& accum, int depth)
{
	glm::mat4 local = toGlm(node->mTransformation);
	std::string name = node->mName.C_Str();

	int thisJoint = parentJoint;
	glm::mat4 childAccum = accum * local;

	if (boneNames.count(name))
	{
		joints.push_back({ name, parentJoint, accum, local, local, glm::mat4(1.0f) });
		thisJoint = (int)joints.size() - 1;
		childAccum = glm::mat4(1.0f);

		// Print the hierarchy so you can see the tree structure
		std::cout << std::string(depth * 2, ' ') << name << "\n";
		depth++;
	}

	for (unsigned int i = 0; i < node->mNumChildren; i++)
		buildSkeleton(node->mChildren[i], boneNames, thisJoint, childAccum, depth);
}

bool loadSkeleton(const std::string& path)
{
	Assimp::Importer importer;
	const aiScene* scene = importer.ReadFile(path, 0);
	if (!scene || !scene->mRootNode)
	{
		std::cout << "Could not load " << path << ": " << importer.GetErrorString() << "\n";
		return false;
	}

	// Which node names are bones? Each mesh lists the bones that deform it.
	std::set<std::string> boneNames;
	for (unsigned int m = 0; m < scene->mNumMeshes; m++)
		for (unsigned int b = 0; b < scene->mMeshes[m]->mNumBones; b++)
			boneNames.insert(scene->mMeshes[m]->mBones[b]->mName.C_Str());

	std::cout << "Skeleton hierarchy:\n";
	buildSkeleton(scene->mRootNode, boneNames, -1, glm::mat4(1.0f), 0);
	std::cout << joints.size() << " joints" << std::endl;
	updateGlobals();
	return !joints.empty();
}

// ---------------------------------------------------------------------------
// Predefined animation clips (keyframes from the Mixamo files)
// ---------------------------------------------------------------------------

struct Track // the keyframes of one joint
{
	int joint;
	std::vector<aiVectorKey> positions;
	std::vector<aiQuatKey> rotations;
	std::vector<aiVectorKey> scalings;
};

struct Clip
{
	std::string name;
	double duration = 0.0;       // in ticks
	double ticksPerSecond = 1.0;
	std::vector<Track> tracks;
};

std::vector<Clip> clips;

bool loadClip(const std::string& path, const std::string& name)
{
	Assimp::Importer importer;
	const aiScene* scene = importer.ReadFile(path, 0);
	if (!scene || scene->mNumAnimations == 0)
	{
		std::cout << "Could not load animation " << path << "\n";
		return false;
	}

	Clip clip;
	clip.name = name;
	for (unsigned int a = 0; a < scene->mNumAnimations; a++)
	{
		const aiAnimation* anim = scene->mAnimations[a];
		clip.duration = glm::max(clip.duration, anim->mDuration);
		if (anim->mTicksPerSecond > 0.0)
			clip.ticksPerSecond = anim->mTicksPerSecond;

		for (unsigned int c = 0; c < anim->mNumChannels; c++)
		{
			const aiNodeAnim* ch = anim->mChannels[c];
			int j = findJoint(ch->mNodeName.C_Str());
			if (j < 0)
				continue; // channel for a node that is not a bone
			Track t;
			t.joint = j;
			t.positions.assign(ch->mPositionKeys, ch->mPositionKeys + ch->mNumPositionKeys);
			t.rotations.assign(ch->mRotationKeys, ch->mRotationKeys + ch->mNumRotationKeys);
			t.scalings.assign(ch->mScalingKeys, ch->mScalingKeys + ch->mNumScalingKeys);
			clip.tracks.push_back(t);
		}
	}
	std::cout << "Clip " << name << ": " << clip.tracks.size() << " tracks, "
	          << clip.duration / clip.ticksPerSecond << " s" << std::endl;
	clips.push_back(clip);
	return true;
}

// Index of the last key whose time is <= t, and the blend factor to the next one.
template <typename Key>
int findKey(const std::vector<Key>& keys, double t, float& f)
{
	int k = 0;
	while (k + 1 < (int)keys.size() && keys[k + 1].mTime <= t)
		k++;
	f = 0.0f;
	if (k + 1 < (int)keys.size())
		f = (float)((t - keys[k].mTime) / (keys[k + 1].mTime - keys[k].mTime));
	return k;
}

glm::vec3 sampleVec(const std::vector<aiVectorKey>& keys, double t)
{
	float f;
	int k = findKey(keys, t, f);
	glm::vec3 a(keys[k].mValue.x, keys[k].mValue.y, keys[k].mValue.z);
	if (k + 1 >= (int)keys.size())
		return a;
	glm::vec3 b(keys[k + 1].mValue.x, keys[k + 1].mValue.y, keys[k + 1].mValue.z);
	return glm::mix(a, b, f); // linear interpolation
}

glm::quat sampleRot(const std::vector<aiQuatKey>& keys, double t)
{
	float f;
	int k = findKey(keys, t, f);
	const aiQuaternion& qa = keys[k].mValue;
	glm::quat a(qa.w, qa.x, qa.y, qa.z);
	if (k + 1 >= (int)keys.size())
		return a;
	const aiQuaternion& qb = keys[k + 1].mValue;
	glm::quat b(qb.w, qb.x, qb.y, qb.z);
	return glm::slerp(a, b, f); // spherical interpolation
}

// Set every joint's local transform from the clip at time `seconds`.
// clip == -1 means the bind (rest) pose.
void applyPose(int clip, double seconds)
{
	for (Joint& j : joints)
		j.local = j.bindLocal;

	if (clip >= 0)
	{
		const Clip& c = clips[clip];
		double t = std::fmod(seconds * c.ticksPerSecond, c.duration);
		for (const Track& tr : c.tracks)
		{
			glm::mat4 m = joints[tr.joint].bindLocal;
			if (!tr.positions.empty() && !tr.rotations.empty() && !tr.scalings.empty())
			{
				m = glm::translate(glm::mat4(1.0f), sampleVec(tr.positions, t)) *
				    glm::mat4_cast(sampleRot(tr.rotations, t)) *
				    glm::scale(glm::mat4(1.0f), sampleVec(tr.scalings, t));
			}
			joints[tr.joint].local = m;
		}
	}
	updateGlobals();
}

// ---------------------------------------------------------------------------
// Small helpers to change one joint "by hand" (used by IK and the procedural moves)
// ---------------------------------------------------------------------------

// Give joint j a new model-space transform. It is stored as a local transform,
// so all its children follow along.
void setGlobal(int j, const glm::mat4& newGlobal)
{
	glm::mat4 parentGlobal = joints[j].parent < 0 ? glm::mat4(1.0f) : joints[joints[j].parent].global;
	joints[j].local = glm::inverse(parentGlobal * joints[j].pre) * newGlobal;
	updateGlobals();
}

// Rotate joint j around its own position, about a model-space axis.
void rotateAbout(int j, const glm::vec3& axis, float angle)
{
	if (j < 0 || angle == 0.0f)
		return;
	glm::vec3 pivot = jointPosition(j);
	setGlobal(j, glm::translate(glm::mat4(1.0f), pivot) * glm::rotate(glm::mat4(1.0f), angle, glm::normalize(axis)) *
	             glm::translate(glm::mat4(1.0f), -pivot) * joints[j].global);
}

// Rotate joint j by `angle`, in the direction that turns `from` toward `to`.
void turnToward(int j, const glm::vec3& from, const glm::vec3& to, float angle)
{
	glm::vec3 axis = glm::cross(from, to);
	if (glm::length(axis) > 1e-6f)
		rotateAbout(j, axis, angle);
}

// Move joint j (and its children) by an offset in model space.
void moveJoint(int j, const glm::vec3& offset)
{
	if (j >= 0)
		setGlobal(j, glm::translate(glm::mat4(1.0f), offset) * joints[j].global);
}

// Body directions in model space, measured from the bind pose at start-up.
glm::vec3 upDir(0, 1, 0), fwdDir(0, 0, 1), leftDir(1, 0, 0);
float modelHeight = 1.0f; // skeleton height in the file's units

// ---------------------------------------------------------------------------
// Inverse Kinematics: FABRIK (Forward And Backward Reaching IK)
// ---------------------------------------------------------------------------
//
// A limb is a chain of 3 joints: root (shoulder / hip), middle (elbow / knee)
// and end (hand / foot). Given a target for the end joint, FABRIK finds new
// joint positions that keep every bone length and put the end on the target:
//   backward pass: put the end on the target, pull the others after it
//   forward pass:  put the root back where it was, push the others after it
// Repeating both passes a few times converges very quickly.
// The new positions are then turned back into joint ROTATIONS, so the result
// is a normal skeleton pose (children such as the fingers follow along).

struct Limb
{
	std::string label;
	int chain[3];   // root, middle, end
	glm::vec3 pole; // direction the middle joint should bend toward (knee forward, elbow back)
};

std::vector<Limb> limbs;

// Build a limb from its end joint: the root and middle are its grandparent and parent.
void addLimb(const std::string& label, const std::string& endJoint, const glm::vec3& pole)
{
	int end = findJoint(endJoint);
	if (end < 0 || joints[end].parent < 0 || joints[joints[end].parent].parent < 0)
		return;
	int mid = joints[end].parent;
	limbs.push_back({ label, { joints[mid].parent, mid, end }, pole });
}

// Rotation (as a matrix) that turns direction a into direction b.
glm::mat4 rotationBetween(glm::vec3 a, glm::vec3 b)
{
	a = glm::normalize(a);
	b = glm::normalize(b);
	glm::vec3 axis = glm::cross(a, b);
	float s = glm::length(axis);
	float c = glm::dot(a, b);
	if (s < 1e-6f)
		return glm::mat4(1.0f); // already aligned (or exactly opposite: leave it)
	return glm::rotate(glm::mat4(1.0f), std::atan2(s, c), axis / s);
}

// Rotate joint j (and with it all its children) around its own position so
// that the direction to its child goes from `from` to `to`.
void rotateJoint(int j, const glm::vec3& from, const glm::vec3& to)
{
	glm::vec3 pivot = jointPosition(j);
	setGlobal(j, glm::translate(glm::mat4(1.0f), pivot) * rotationBetween(from, to) *
	             glm::translate(glm::mat4(1.0f), -pivot) * joints[j].global);
}

// Returns true if the target could be reached.
bool solveIK(const Limb& limb, const glm::vec3& target)
{
	const int* c = limb.chain;
	glm::vec3 p[3] = { jointPosition(c[0]), jointPosition(c[1]), jointPosition(c[2]) };
	float len[2] = { glm::distance(p[0], p[1]), glm::distance(p[1], p[2]) };
	glm::vec3 root = p[0];

	bool reachable = glm::distance(root, target) <= len[0] + len[1];
	if (!reachable)
	{
		// Out of reach: stretch the limb straight toward the target.
		glm::vec3 dir = glm::normalize(target - root);
		p[1] = root + dir * len[0];
		p[2] = p[1] + dir * len[1];
	}
	else
	{
		// Start from a guess bent toward the pole, so knees and elbows bend the natural way.
		p[1] += limb.pole * (0.3f * len[0]);

		for (int iter = 0; iter < 10; iter++)
		{
			// Backward: end -> root
			p[2] = target;
			for (int i = 1; i >= 0; i--)
				p[i] = p[i + 1] + glm::normalize(p[i] - p[i + 1]) * len[i];
			// Forward: root -> end
			p[0] = root;
			for (int i = 0; i < 2; i++)
				p[i + 1] = p[i] + glm::normalize(p[i + 1] - p[i]) * len[i];

			if (glm::distance(p[2], target) < 1e-4f * (len[0] + len[1]))
				break;
		}
	}

	// Positions -> rotations, from the root down the chain.
	for (int i = 0; i < 2; i++)
		rotateJoint(c[i], jointPosition(c[i + 1]) - jointPosition(c[i]), p[i + 1] - p[i]);

	return reachable;
}

const Limb* findLimb(const std::string& label)
{
	for (const Limb& l : limbs)
		if (l.label == label)
			return &l;
	return nullptr;
}

// ---------------------------------------------------------------------------
// Procedural moves: new motion made from an existing clip + a few rules,
// again without any training data. A real Mixamo clip (running.dae /
// dance.dae in res/aj) is used instead when it is there.
// ---------------------------------------------------------------------------

enum Style { PLAIN, RUN, DANCE };

struct Move
{
	std::string name;
	int clip;    // base clip (-1 = bind pose)
	float speed; // playback speed of the base clip
	Style style; // what is added on top of it
};

std::vector<Move> moves;

struct Body // joints the procedural moves need (-1 if missing)
{
	int hips, spine, head, lArm, rArm, lFore, rFore, lHand, rHand, spine0, spine2;
} body;

const double PI = 3.14159265358979;

// How much a thigh points forward (+1) or back (-1), for syncing arms with legs.
float thighForward(const Limb* leg)
{
	if (!leg)
		return 0.0f;
	return glm::dot(glm::normalize(jointPosition(leg->chain[1]) - jointPosition(leg->chain[0])), fwdDir);
}

// Run (female, key 7) = the walk clip played faster, plus: body leaning
// forward, elbows bent to ~90 degrees and a bounce of the hips twice per
// cycle (one per stride).
void applyRun(double seconds, const Clip& c)
{
	double phase = std::fmod(seconds * c.ticksPerSecond, c.duration) / c.duration; // 0..1 per cycle
	moveJoint(body.hips, upDir * (0.025f * modelHeight * (float)std::fabs(std::sin(2.0 * PI * phase))));
	turnToward(body.spine, upDir, fwdDir, glm::radians(15.0f));
	turnToward(body.lFore, -upDir, fwdDir, glm::radians(80.0f));
	turnToward(body.rFore, -upDir, fwdDir, glm::radians(80.0f));
}

// Power sprint (male, key 7): the walk clip played even faster, a stronger
// forward lean, a higher bounce, big arm pumps opposite to the legs, elbows
// at ~95 degrees and a knee drive (the forward thigh is lifted higher).
void applyPowerRun(double seconds, const Clip& c)
{
	double phase = std::fmod(seconds * c.ticksPerSecond, c.duration) / c.duration;
	const Limb* lLeg = findLimb("left foot");
	const Limb* rLeg = findLimb("right foot");
	float fL = thighForward(lLeg), fR = thighForward(rLeg);

	moveJoint(body.hips, upDir * (0.045f * modelHeight * (float)std::fabs(std::sin(2.0 * PI * phase))));
	turnToward(body.spine, upDir, fwdDir, glm::radians(24.0f));
	turnToward(body.head, fwdDir, upDir, glm::radians(10.0f)); // eyes forward, not at the floor

	// Knee drive: the forward thigh lifts and its knee bends, so the shin
	// hangs down instead of kicking out
	const Limb* legs[2] = { lLeg, rLeg };
	float fwd[2] = { fL, fR };
	for (int i = 0; i < 2; i++)
		if (legs[i])
		{
			float lift = glm::radians(30.0f) * glm::clamp(2.0f * fwd[i], 0.0f, 1.0f);
			turnToward(legs[i]->chain[0], -upDir, fwdDir, lift);
			turnToward(legs[i]->chain[1], -upDir, fwdDir, -1.6f * lift);
		}

	// Arms pump opposite to the legs (left arm forward when the right leg is forward)
	float pump = glm::clamp(2.5f * (fR - fL), -1.0f, 1.0f) * glm::radians(32.0f);
	turnToward(body.lArm, -upDir, fwdDir, pump);
	turnToward(body.rArm, -upDir, fwdDir, -pump);
	turnToward(body.lFore, -upDir, fwdDir, glm::radians(85.0f));
	turnToward(body.rFore, -upDir, fwdDir, glm::radians(85.0f));
}

// Dance (120 bpm) on top of the idle clip: the hips sway, bounce on every beat
// and twist, the spine bends against the hips, the arms pump in turn and the
// head nods. The feet are pinned to the floor with the IK solver, so the
// knees bend by themselves when the hips go down.
// The feminine version sways and twists the hips more and tilts the head.
// Feminine dance: slow hip figure-eight, soft knees that dip in turn, and
// flowing arms - one hand drifts up over the head while the other rests low
// near the hip, then they swap. Wrists and elbows stay rounded.
void applyFeminineDance(double seconds)
{
	float b = (float)(PI * seconds);   // one full figure-eight every 2 seconds
	float s = std::sin(b), c = std::cos(b), s2 = std::sin(2.0f * b);
	float H = modelHeight;
	const Limb* lFoot = findLimb("left foot");
	const Limb* rFoot = findLimb("right foot");
	glm::vec3 lFootPos = lFoot ? jointPosition(lFoot->chain[2]) : glm::vec3(0);
	glm::vec3 rFootPos = rFoot ? jointPosition(rFoot->chain[2]) : glm::vec3(0);

	// Hips: side to side plus a forward/back figure-eight, a soft knee dip
	moveJoint(body.hips, -upDir * (0.02f * H * (0.5f - 0.5f * std::cos(2.0f * b)))
	                    + leftDir * (0.035f * H * s) + fwdDir * (0.012f * H * s2));
	turnToward(body.hips, leftDir, upDir, glm::radians(7.0f) * s);   // hip rises on the side it moves to
	rotateAbout(body.hips, upDir, glm::radians(10.0f) * c);
	// Upper body: counters the hips so the chest stays calm, shoulders roll a little
	turnToward(body.spine0, leftDir, upDir, glm::radians(-6.0f) * s);
	rotateAbout(body.spine0, upDir, glm::radians(-7.0f) * c);
	rotateAbout(body.spine2, fwdDir, glm::radians(3.0f) * s2);

	// Arms: a = 0..1 is how high the left hand is; the right does the opposite
	float a = 0.5f + 0.5f * s;
	float lUp = glm::radians(25.0f + 115.0f * a);        // 25 deg (low) .. 140 deg (over the head)
	float rUp = glm::radians(25.0f + 115.0f * (1.0f - a));
	turnToward(body.lArm, -upDir, leftDir, lUp);
	turnToward(body.rArm, -upDir, -leftDir, rUp);
	turnToward(body.lArm, leftDir, fwdDir, glm::radians(20.0f));  // arms a little in front of the body
	turnToward(body.rArm, -leftDir, fwdDir, glm::radians(20.0f));
	// Elbows: the raised arm curves over the head, the low one bends toward the hip
	if (body.lFore >= 0 && body.lHand >= 0)
		turnToward(body.lFore, jointPosition(body.lHand) - jointPosition(body.lFore),
		           a > 0.5f ? -leftDir : fwdDir, glm::radians(35.0f + 25.0f * std::fabs(2.0f * a - 1.0f)));
	if (body.rFore >= 0 && body.rHand >= 0)
		turnToward(body.rFore, jointPosition(body.rHand) - jointPosition(body.rFore),
		           a < 0.5f ? leftDir : fwdDir, glm::radians(35.0f + 25.0f * std::fabs(2.0f * a - 1.0f)));

	// Head follows the raised hand a little
	rotateAbout(body.head, fwdDir, glm::radians(6.0f) * s);
	rotateAbout(body.head, upDir, glm::radians(8.0f) * s);

	if (lFoot) solveIK(*lFoot, lFootPos);
	if (rFoot) solveIK(*rFoot, rFootPos);
}

void applyDance(double seconds, bool feminine)
{
	if (feminine) { applyFeminineDance(seconds); return; }
	float b = (float)(2.0 * PI * seconds); // one full left-right sway per second
	float s = std::sin(b);
	float hipAmount = feminine ? 1.4f : 1.0f;
	const Limb* lFoot = findLimb("left foot");
	const Limb* rFoot = findLimb("right foot");
	glm::vec3 lFootPos = lFoot ? jointPosition(lFoot->chain[2]) : glm::vec3(0);
	glm::vec3 rFootPos = rFoot ? jointPosition(rFoot->chain[2]) : glm::vec3(0);

	float bounce = 0.04f * modelHeight * (0.5f - 0.5f * std::cos(2.0f * b)); // down on every beat
	moveJoint(body.hips, -upDir * bounce + leftDir * (0.03f * hipAmount * modelHeight * s));
	rotateAbout(body.hips, upDir, glm::radians(15.0f * hipAmount) * s);
	if (feminine)
		turnToward(body.hips, leftDir, upDir, glm::radians(6.0f) * s); // hip pops side to side
	rotateAbout(body.spine, fwdDir, glm::radians(8.0f) * s);

	// Arms go up and down in turn, forearms bent upward
	turnToward(body.lArm, -upDir, leftDir, glm::radians(75.0f + 55.0f * s));
	turnToward(body.rArm, -upDir, -leftDir, glm::radians(75.0f - 55.0f * s));
	if (body.lFore >= 0 && body.lHand >= 0)
		turnToward(body.lFore, jointPosition(body.lHand) - jointPosition(body.lFore), upDir, glm::radians(50.0f));
	if (body.rFore >= 0 && body.rHand >= 0)
		turnToward(body.rFore, jointPosition(body.rHand) - jointPosition(body.rFore), upDir, glm::radians(50.0f));

	rotateAbout(body.head, glm::cross(upDir, fwdDir), glm::radians(10.0f) * std::sin(2.0f * b));
	if (feminine)
		rotateAbout(body.head, fwdDir, glm::radians(4.0f) * s); // head tilts a little with the sway

	// Keep the feet planted
	if (lFoot) solveIK(*lFoot, lFootPos);
	if (rFoot) solveIK(*rFoot, rFootPos);
}

// Feminine side-step (keys 4 / 5 for the female). The Mixamo strafe clips
// turn the body and cross the legs in a crouch, which looks wrong on her, so
// she steps sideways procedurally on top of the idle pose instead: the body
// keeps facing forward, the leading foot lifts and steps out, the other one
// follows, and the hips shift over whichever foot is on the floor.
// dir = +1 steps to her left, -1 to her right.
void applySideStep(double seconds, float dir)
{
	const Limb* lFoot = findLimb("left foot");
	const Limb* rFoot = findLimb("right foot");
	if (!lFoot || !rFoot)
		return;
	float H = modelHeight;
	float p = (float)std::fmod(seconds / 1.1, 1.0);   // one step pair every 1.1 s
	float stride = 0.16f * H, lift = 0.06f * H;
	glm::vec3 side = leftDir * dir;

	// Offset of one foot along the step direction, and its height.
	// Swing (first half of its cycle): lift and move from -stride/2 to +stride/2.
	// Stance (second half): on the floor, sliding back as the body passes over.
	// base: the lead foot works between 0 and +stride (out to its side), the
	// trailing foot between -stride and 0 (on its own side), so the feet
	// never come closer than in the idle and the legs never cross.
	auto footOffset = [&](float q, float base, glm::vec3& out)
	{
		q = q - std::floor(q);
		if (q < 0.5f)
		{
			float u = q / 0.5f;
			float x = -0.5f * stride + stride * glm::smoothstep(0.0f, 1.0f, u);
			out = side * (x + base) + upDir * (lift * std::sin(glm::pi<float>() * u));
		}
		else
			out = side * (0.5f * stride - stride * (q - 0.5f) / 0.5f + base);
	};
	const Limb* lead = dir > 0 ? lFoot : rFoot;
	const Limb* trail = dir > 0 ? rFoot : lFoot;
	glm::vec3 leadPos = jointPosition(lead->chain[2]);
	glm::vec3 trailPos = jointPosition(trail->chain[2]);
	glm::vec3 oLead, oTrail;
	footOffset(p, 0.5f * stride, oLead);
	footOffset(p + 0.5f, -0.5f * stride, oTrail);

	// Hips: over the trailing foot while the lead swings, then over the lead
	float weight = std::sin(2.0f * glm::pi<float>() * p); // +1 = on the trailing foot
	moveJoint(body.hips, -side * (0.035f * H * weight) - upDir * (0.006f * H));
	turnToward(body.hips, side, upDir, glm::radians(6.0f) * weight);
	turnToward(body.spine0, side, upDir, glm::radians(-3.0f) * weight);
	// Arms float a little away from the body on the leading side
	turnToward(dir > 0 ? body.lArm : body.rArm, -upDir, side, glm::radians(14.0f) * (0.5f + 0.5f * weight));

	solveIK(*lead, leadPos + oLead);
	solveIK(*trail, trailPos + oTrail);
}

// Feminine style layer, added on top of any clip for the female character:
//  - the hip over the standing leg goes up and turns a little (hip sway);
//    the spine bends back the other way so the shoulders stay level,
//  - in the idle the weight rests on one leg (contrapposto) with a head tilt,
//  - chest slightly up, arms closer to the body, elbows a bit more bent,
//  - narrower steps: each foot is moved toward the centre line,
//  - the feet are then put back on the floor with IK.
void applyFeminine(bool idle, bool sideways)
{
	const Limb* lFoot = findLimb("left foot");
	const Limb* rFoot = findLimb("right foot");
	if (!lFoot || !rFoot)
		return;
	float H = modelHeight;
	glm::vec3 lPos = jointPosition(lFoot->chain[2]);
	glm::vec3 rPos = jointPosition(rFoot->chain[2]);
	glm::vec3 hipsPos = jointPosition(body.hips);

	// Which leg carries the weight: +1 = left, -1 = right (the lower foot).
	// A soft curve, so the hips roll smoothly from side to side instead of
	// snapping over at every step.
	float w = idle ? 1.0f : std::tanh((rPos.y - lPos.y) / (0.04f * H));
	float tilt = glm::radians(idle ? 5.0f : (sideways ? 3.0f : 5.0f)) * w;

	moveJoint(body.hips, -upDir * (0.004f * H)); // so the raised hip does not lift the foot
	turnToward(body.hips, leftDir, upDir, tilt);  // raise the hip over the standing leg
	rotateAbout(body.hips, upDir, glm::radians(3.0f) * w);
	turnToward(body.spine0, leftDir, upDir, -0.8f * tilt); // shoulders stay level
	rotateAbout(body.spine0, upDir, glm::radians(-2.0f) * w);
	turnToward(body.spine2, fwdDir, upDir, glm::radians(2.0f)); // chest up
	if (idle)
		rotateAbout(body.head, fwdDir, glm::radians(4.0f));

	turnToward(body.lArm, leftDir, -upDir, glm::radians(5.0f)); // arms closer to the body
	turnToward(body.rArm, -leftDir, -upDir, glm::radians(5.0f));
	turnToward(body.lFore, -upDir, fwdDir, glm::radians(10.0f));
	turnToward(body.rFore, -upDir, fwdDir, glm::radians(10.0f));

	// Slightly narrower steps (not in the idle, nor when stepping sideways,
	// where pulling the feet in would make the legs cross), then plant the feet
	if (!idle && !sideways)
	{
		lPos -= leftDir * (0.15f * glm::dot(lPos - hipsPos, leftDir));
		rPos -= leftDir * (0.15f * glm::dot(rPos - hipsPos, leftDir));
	}
	solveIK(*lFoot, lPos);
	solveIK(*rFoot, rPos);
}

// The two unrigged characters: auto-rig, skin weights, retargeting, skinning
#include "character.hpp"

Character characters[2];  // 0 = female, 1 = male
int currentCharacter = 0;
bool isFemale() { return currentCharacter == 0; }

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

void drawGrid()
{
	glLineWidth(1.0f);
	glColor3f(0.3f, 0.3f, 0.3f);
	glBegin(GL_LINES);
	for (int i = -10; i <= 10; i++)
	{
		float t = i * 0.1f;
		glVertex3f(t, 0, -1); glVertex3f(t, 0, 1);
		glVertex3f(-1, 0, t); glVertex3f(1, 0, t);
	}
	glEnd();
}

void drawSkeleton(const Limb* highlight)
{
	// Bones: a line from each joint to its parent (the IK limb in green)
	glLineWidth(3.0f);
	glBegin(GL_LINES);
	for (int i = 0; i < (int)joints.size(); i++)
	{
		if (joints[i].parent < 0)
			continue;
		bool inLimb = highlight && (i == highlight->chain[1] || i == highlight->chain[2]);
		if (inLimb) glColor3f(0.3f, 1.0f, 0.4f);
		else        glColor3f(1.0f, 1.0f, 1.0f);
		glVertex3fv(glm::value_ptr(jointPosition(joints[i].parent)));
		glVertex3fv(glm::value_ptr(jointPosition(i)));
	}
	glEnd();

	// Joints: a dot at each joint
	glPointSize(7.0f);
	glColor3f(1.0f, 0.3f, 0.3f);
	glBegin(GL_POINTS);
	for (int i = 0; i < (int)joints.size(); i++)
		glVertex3fv(glm::value_ptr(jointPosition(i)));
	glEnd();
}

// The IK target: a small 3D cross (yellow if reachable, orange if not).
void drawTarget(const glm::vec3& t, bool reachable)
{
	float s = 0.04f;
	glLineWidth(2.0f);
	if (reachable) glColor3f(1.0f, 0.9f, 0.2f);
	else           glColor3f(1.0f, 0.5f, 0.1f);
	glBegin(GL_LINES);
	glVertex3f(t.x - s, t.y, t.z); glVertex3f(t.x + s, t.y, t.z);
	glVertex3f(t.x, t.y - s, t.z); glVertex3f(t.x, t.y + s, t.z);
	glVertex3f(t.x, t.y, t.z - s); glVertex3f(t.x, t.y, t.z + s);
	glEnd();
	glPointSize(10.0f);
	glBegin(GL_POINTS);
	glVertex3fv(glm::value_ptr(t));
	glEnd();
}

// ---------------------------------------------------------------------------
// State changed by the keyboard
// ---------------------------------------------------------------------------

int currentMove = -1;   // index in `moves`, -1 = bind pose
bool paused = false;
bool ikOn = false;
int currentLimb = 0;
bool snapTarget = true; // put the target on the limb's end at the next frame

// What is drawn (key M)
enum View { VIEW_MESH, VIEW_MESH_BONES, VIEW_WEIGHTS, VIEW_SKELETON, VIEW_COUNT };
const char* viewNames[] = { "mesh", "mesh + bones", "skin weights", "mixamo skeleton" };
int viewMode = VIEW_SKELETON;

bool showGui = true;         // the control panel (key H)
float playbackSpeed = 1.0f;  // animation speed, set on the panel

void onKey(GLFWwindow* window, int key, int, int action, int)
{
	if (action != GLFW_PRESS)
		return;
	if (key == GLFW_KEY_ESCAPE) glfwSetWindowShouldClose(window, true);
	if (key == GLFW_KEY_0) currentMove = -1;
	if (key >= GLFW_KEY_1 && key <= GLFW_KEY_9 && key - GLFW_KEY_1 < (int)moves.size())
		currentMove = key - GLFW_KEY_1;
	if (key == GLFW_KEY_P) paused = !paused;
	if (key == GLFW_KEY_F) { ikOn = !ikOn; snapTarget = true; }
	if (key == GLFW_KEY_TAB && !limbs.empty()) { currentLimb = (currentLimb + 1) % limbs.size(); snapTarget = true; }
	if (key == GLFW_KEY_R) snapTarget = true;
	if (key == GLFW_KEY_M) viewMode = (viewMode + 1) % VIEW_COUNT;
	if (key == GLFW_KEY_G && characters[1 - currentCharacter].loaded) currentCharacter = 1 - currentCharacter;
	if (key == GLFW_KEY_H) showGui = !showGui;
}

// ---------------------------------------------------------------------------
// Control panel (Nuklear). Everything on it can also be done with the keys.
// ---------------------------------------------------------------------------

bool guiWantsMouse = false; // the mouse is over the panel or using one of its widgets
float wheelTicks = 0.0f;    // mouse wheel turns not used by the panel: camera zoom

void onScroll(GLFWwindow* window, double xoff, double yoff)
{
	nk_gflw3_scroll_callback(window, xoff, yoff); // the panel scrolls too
	if (!guiWantsMouse)
		wheelTicks += (float)yoff;
}

void section(nk_context* ctx, const char* title)
{
	nk_layout_row_dynamic(ctx, 22, 1);
	nk_label_colored(ctx, title, NK_TEXT_LEFT, nk_rgb(120, 180, 255));
}

void drawGui(nk_context* ctx, int winHeight, float& angle, float& distance,
             glm::vec3& target, double& animTime, bool reachable)
{
	// Initial size only: the panel can then be moved, resized and collapsed
	float panelHeight = (float)glm::min(winHeight - 20, 760);
	if (nk_begin(ctx, "Controls", nk_rect(10, 10, 280, panelHeight),
	             NK_WINDOW_BORDER | NK_WINDOW_MOVABLE | NK_WINDOW_SCALABLE |
	             NK_WINDOW_TITLE | NK_WINDOW_MINIMIZABLE))
	{
		// Character (only the ones that loaded)
		if (characters[0].loaded || characters[1].loaded)
		{
			section(ctx, "Character");
			nk_layout_row_dynamic(ctx, 22, 2);
			for (int i = 0; i < 2; i++)
				if (characters[i].loaded && nk_option_label(ctx, characters[i].name.c_str(), currentCharacter == i))
					currentCharacter = i;
		}

		section(ctx, "View");
		nk_layout_row_dynamic(ctx, 24, 1);
		viewMode = nk_combo(ctx, viewNames, VIEW_COUNT, viewMode, 22, nk_vec2(230, 120));

		section(ctx, "Animation");
		nk_layout_row_dynamic(ctx, 22, 2);
		if (nk_option_label(ctx, "bind pose", currentMove == -1))
			currentMove = -1;
		for (int i = 0; i < (int)moves.size(); i++)
		{
			// "run (procedural)" -> "run" so it fits; the window title has the full name
			std::string label = moves[i].name.substr(0, moves[i].name.find(" (procedural)"));
			if (nk_option_label(ctx, label.c_str(), currentMove == i))
				currentMove = i;
		}
		nk_layout_row_dynamic(ctx, 26, 2);
		if (nk_button_label(ctx, paused ? "Play" : "Pause"))
			paused = !paused;
		if (nk_button_label(ctx, "Restart"))
			animTime = 0.0;
		nk_layout_row_dynamic(ctx, 24, 1);
		nk_property_float(ctx, "#Speed:", 0.1f, &playbackSpeed, 3.0f, 0.1f, 0.01f);

		section(ctx, "Inverse kinematics");
		nk_layout_row_dynamic(ctx, 22, 1);
		int on = ikOn;
		if (nk_checkbox_label(ctx, "Grab a hand / foot", &on))
		{
			ikOn = on != 0;
			snapTarget = true;
		}
		if (ikOn && !limbs.empty())
		{
			std::vector<const char*> names;
			for (const Limb& l : limbs)
				names.push_back(l.label.c_str());
			nk_layout_row_dynamic(ctx, 24, 1);
			int picked = nk_combo(ctx, names.data(), (int)names.size(), currentLimb, 22, nk_vec2(230, 110));
			if (picked != currentLimb)
			{
				currentLimb = picked;
				snapTarget = true;
			}
			nk_property_float(ctx, "#Target X:", -2.0f, &target.x, 2.0f, 0.01f, 0.005f);
			nk_property_float(ctx, "#Target Y:", -0.5f, &target.y, 2.0f, 0.01f, 0.005f);
			nk_property_float(ctx, "#Target Z:", -2.0f, &target.z, 2.0f, 0.01f, 0.005f);
			nk_layout_row_dynamic(ctx, 26, 2);
			if (reachable) nk_label_colored(ctx, "reached", NK_TEXT_LEFT, nk_rgb(255, 230, 50));
			else           nk_label_colored(ctx, "out of reach", NK_TEXT_LEFT, nk_rgb(255, 130, 30));
			if (nk_button_label(ctx, "Reset target"))
				snapTarget = true;
		}

		section(ctx, "Camera");
		nk_layout_row_dynamic(ctx, 24, 1);
		float degrees = glm::degrees(std::remainder(angle, 2.0f * (float)PI));
		nk_property_float(ctx, "#Orbit:", -180.0f, &degrees, 180.0f, 5.0f, 0.5f);
		angle = glm::radians(degrees);
		nk_property_float(ctx, "#Distance:", 0.5f, &distance, 10.0f, 0.1f, 0.02f);
		if (nk_button_label(ctx, "Reset camera"))
		{
			angle = 0.0f;
			distance = 2.5f;
		}

		nk_layout_row_dynamic(ctx, 18, 1);
		nk_label_colored(ctx, "H: hide panel", NK_TEXT_LEFT, nk_rgb(150, 150, 150));
		nk_label_colored(ctx, "Drag: orbit   Wheel: zoom", NK_TEXT_LEFT, nk_rgb(150, 150, 150));
	}
	guiWantsMouse = nk_window_is_any_hovered(ctx) || nk_item_is_any_active(ctx);
	nk_end(ctx);
}

// ---------------------------------------------------------------------------

// Where the resource files are: a "res" folder next to the exe (the packaged
// version you can copy anywhere), otherwise the project's res folder.
#ifdef _WIN32
extern "C" __declspec(dllimport) unsigned long __stdcall GetModuleFileNameA(void*, char*, unsigned long);
#endif
std::string resourcePath(const char* projectPath, const char* relative)
{
#ifdef _WIN32
	char buf[1024];
	unsigned long n = GetModuleFileNameA(nullptr, buf, sizeof(buf));
	std::string dir(buf, n);
	dir = dir.substr(0, dir.find_last_of("\\/") + 1);
	if (std::ifstream(dir + relative))
		return dir + relative;
#endif
	return projectPath;
}

int main()
{
	if (!loadSkeleton(resourcePath(MODEL_PATH, "res/aj/aj.dae")))
		return -1;

	// Predefined clips (keys 1..6)
	std::string res = resourcePath(MODEL_PATH, "res/aj/aj.dae"); // the clips sit next to the model
	res = res.substr(0, res.find_last_of("\\/"));
	loadClip(res + "/breathing_idle.dae", "idle");
	loadClip(res + "/walking.dae", "walk");
	loadClip(res + "/walking_backwards.dae", "walk back");
	loadClip(res + "/left_strafe_walking.dae", "strafe left");
	loadClip(res + "/right_strafe_walking.dae", "strafe right");
	loadClip(res + "/jump.dae", "jump");
	for (int i = 0; i < (int)clips.size(); i++)
		moves.push_back({ clips[i].name, i, 1.0f, PLAIN });

	// Which way is forward / left? Measured on the bind pose (toes point forward).
	int lFootJ = findJoint("LeftFoot"), lToe = findJoint("LeftToeBase");
	int lArmJ = findJoint("LeftArm"), rArmJ = findJoint("RightArm");
	if (lFootJ >= 0 && lToe >= 0)
	{
		glm::vec3 f = jointPosition(lToe) - jointPosition(lFootJ);
		f.y = 0.0f;
		if (glm::length(f) > 1e-6f) fwdDir = glm::normalize(f);
	}
	if (lArmJ >= 0 && rArmJ >= 0)
	{
		glm::vec3 l = jointPosition(lArmJ) - jointPosition(rArmJ);
		l.y = 0.0f;
		if (glm::length(l) > 1e-6f) leftDir = glm::normalize(l);
	}
	body = { findJoint("Hips"), findJoint("Spine1"), findJoint("Head"), lArmJ, rArmJ,
	         findJoint("LeftForeArm"), findJoint("RightForeArm"), findJoint("LeftHand"), findJoint("RightHand"),
	         findJoint("Spine"), findJoint("Spine2") };

	// IK limbs: knees bend forward, elbows bend backward.
	addLimb("left hand", "LeftHand", -fwdDir);
	addLimb("right hand", "RightHand", -fwdDir);
	addLimb("left foot", "LeftFoot", fwdDir);
	addLimb("right foot", "RightFoot", fwdDir);

	// Run and dance (keys 7, 8): a real Mixamo clip if the file is there,
	// otherwise made procedurally from the walk / idle clips.
	if (std::ifstream(res + "/running.dae") && loadClip(res + "/running.dae", "run"))
		moves.push_back({ "run", (int)clips.size() - 1, 1.0f, PLAIN });
	else if (clips.size() > 1)
		moves.push_back({ "run (procedural)", 1, 1.7f, RUN });
	if (std::ifstream(res + "/dance.dae") && loadClip(res + "/dance.dae", "dance"))
		moves.push_back({ "dance", (int)clips.size() - 1, 1.0f, PLAIN });
	else if (!clips.empty())
		moves.push_back({ "dance (procedural)", 0, 1.0f, DANCE });

	// Fit the skeleton to a height of 1 with its feet on the floor (y = 0),
	// so it doesn't matter what units the file uses.
	glm::vec3 lo = jointPosition(0), hi = lo;
	for (int i = 0; i < (int)joints.size(); i++)
	{
		lo = glm::min(lo, jointPosition(i));
		hi = glm::max(hi, jointPosition(i));
	}
	float height = hi.y - lo.y;
	modelHeight = height;
	glm::mat4 fit = glm::scale(glm::mat4(1.0f), glm::vec3(1.0f / height)) *
	                glm::translate(glm::mat4(1.0f), glm::vec3(-(lo.x + hi.x) / 2, -lo.y, -(lo.z + hi.z) / 2));
	glm::mat4 unfit = glm::inverse(fit);

	// The two unrigged characters (the Mixamo skeleton is still in its rest pose here)
	setupSourceRestPose();
	setupCharacter(characters[0], "female", resourcePath(FEMALE_PATH, "res/female/female.glb"));
	setupCharacter(characters[1], "male", resourcePath(MALE_PATH, "res/male/male.glb"));
	if (!characters[0].loaded && characters[1].loaded)
		currentCharacter = 1;
	if (characters[0].loaded || characters[1].loaded)
		viewMode = VIEW_MESH;

	glfwInit();
	GLFWwindow* window = glfwCreateWindow(1280, 720, "Skeleton", NULL, NULL);
	if (!window)
	{
		std::cout << "Failed to create window\n";
		glfwTerminate();
		return -1;
	}
	glfwMakeContextCurrent(window);
	glfwSwapInterval(1);
	glfwSetKeyCallback(window, onKey);

	// Control panel: Nuklear takes the mouse buttons, text and wheel; the
	// wheel goes through onScroll so it can also zoom the camera
	nk_context* gui = nk_glfw3_init(window, NK_GLFW3_INSTALL_CALLBACKS);
	nk_font_atlas* atlas;
	nk_glfw3_font_stash_begin(&atlas);
	nk_font* font = nk_font_atlas_add_default(atlas, 16.0f, nullptr);
	nk_glfw3_font_stash_end();
	nk_style_set_font(gui, &font->handle);
	// Selected radio buttons / ticked boxes in blue, so the choice stands out
	nk_color accent = nk_rgb(120, 180, 255);
	gui->style.option.cursor_normal = gui->style.option.cursor_hover = nk_style_item_color(accent);
	gui->style.checkbox.cursor_normal = gui->style.checkbox.cursor_hover = nk_style_item_color(accent);
	glfwSetScrollCallback(window, onScroll);
	// The panel reads the mouse buttons once per frame: keep a quick click
	// (press + release between two frames) from being missed
	glfwSetInputMode(window, GLFW_STICKY_MOUSE_BUTTONS, GLFW_TRUE);

	glEnable(GL_DEPTH_TEST);
	uploadTexture(characters[0]);
	uploadTexture(characters[1]);

	float angle = 0.0f;       // orbit angle around the skeleton
	float distance = 2.5f;    // camera distance
	double animTime = 0.0;    // seconds into the current clip

	// Screenshot mode (for the report / testing): set SKEL_OUT=<file prefix> and
	// optionally SKEL_CHAR (0 female, 1 male), SKEL_MOVE (key 0..8), SKEL_VIEW
	// (0..3, like key M), SKEL_ANGLE (camera, radians), SKEL_DIST (camera distance) and SKEL_TIMES (animation
	// times in seconds, e.g. "0.2,0.5"). One .bmp per time, then the program ends.
	const char* shotOut = std::getenv("SKEL_OUT");
	std::vector<double> shotTimes;
	size_t shotIndex = 0;
	if (shotOut)
	{
		auto envInt = [](const char* n, int d) { const char* v = std::getenv(n); return v ? std::atoi(v) : d; };
		if (characters[envInt("SKEL_CHAR", 0)].loaded) currentCharacter = envInt("SKEL_CHAR", 0);
		int key = envInt("SKEL_MOVE", 0);
		currentMove = key >= 1 && key <= (int)moves.size() ? key - 1 : -1;
		viewMode = envInt("SKEL_VIEW", viewMode) % VIEW_COUNT;
		if (std::getenv("SKEL_ANGLE")) angle = (float)std::atof(std::getenv("SKEL_ANGLE"));
		if (std::getenv("SKEL_DIST")) distance = (float)std::atof(std::getenv("SKEL_DIST"));
		std::string times = std::getenv("SKEL_TIMES") ? std::getenv("SKEL_TIMES") : "0";
		for (size_t p = 0; p != std::string::npos; p = times.find(',', p) == std::string::npos ? std::string::npos : times.find(',', p) + 1)
			shotTimes.push_back(std::atof(times.c_str() + p));
	}
	glm::vec3 target(0.0f);   // IK target, in the same units as the grid (height = 1)
	bool reachable = true;
	std::string lastTitle;
	double lastTime = glfwGetTime();
	bool dragging = false, wasMouseDown = false; // mouse orbit
	double lastMouseX = 0.0;

	while (!glfwWindowShouldClose(window))
	{
		double now = glfwGetTime();
		float dt = (float)(now - lastTime);
		lastTime = now;

		// Camera input (held keys)
		if (glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS)  angle -= 1.5f * dt;
		if (glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) angle += 1.5f * dt;
		if (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS)    distance = glm::max(0.5f, distance - 2.0f * dt);
		if (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS)  distance += 2.0f * dt;

		// Camera input (mouse): drag outside the panel = orbit, wheel = zoom
		double mouseX, mouseY;
		glfwGetCursorPos(window, &mouseX, &mouseY);
		bool mouseDown = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
		if (mouseDown && !wasMouseDown)
			dragging = !guiWantsMouse; // a drag that starts on the panel belongs to the panel
		if (!mouseDown)
			dragging = false;
		if (dragging)
			angle -= 0.01f * (float)(mouseX - lastMouseX);
		wasMouseDown = mouseDown;
		lastMouseX = mouseX;
		distance = glm::clamp(distance * std::pow(0.9f, wheelTicks), 0.5f, 10.0f);
		wheelTicks = 0.0f;

		// IK target input (held keys)
		float speed = 0.5f * dt;
		if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) target.x -= speed;
		if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) target.x += speed;
		if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) target.y -= speed;
		if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) target.y += speed;
		if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) target.z -= speed;
		if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) target.z += speed;

		// 1) Animation: pose from the predefined clip (or the bind pose),
		//    plus the procedural layer for run / dance
		if (shotOut)
			animTime = shotTimes[shotIndex]; // exact time for the screenshot
		else if (!paused)
			animTime += dt * playbackSpeed;
		const Move* move = currentMove < 0 ? nullptr : &moves[currentMove];
		// Male / female animation styles are switched off for now: both
		// characters play the original moves (the ones used with the robot).
		// Set genderStyles = true to bring back the feminine layer, her
		// side-step and dance, and the male power sprint.
		const bool genderStyles = false;
		bool female = isFemale() && characters[0].loaded;
		bool styled = genderStyles;
		float playSpeed = move ? move->speed : 1.0f;
		if (styled && move && move->style == RUN && !female)
			playSpeed *= 1.15f; // the male power sprint is a little faster
		double clipTime = animTime * playSpeed;
		applyPose(move ? move->clip : -1, clipTime);
		if (move && move->style == RUN && (female || !styled)) applyRun(clipTime, clips[move->clip]);
		if (move && move->style == RUN && !female && styled) applyPowerRun(clipTime, clips[move->clip]);
		if (move && move->style == DANCE)                     applyDance(animTime, female && styled);
		bool sideStep = move && move->clip >= 0 && clips[move->clip].name.find("strafe") != std::string::npos;
		if (styled && female && sideStep)
		{
			applyPose(0, clipTime); // her side-step is built on the idle
			applySideStep(clipTime, clips[move->clip].name.find("left") != std::string::npos ? 1.0f : -1.0f);
		}
		// Female style on top of the clips (the dance has its own feminine version)
		if (styled && female && move && move->style != DANCE && move->name != "jump")
			applyFeminine(move->clip == 0 && move->style == PLAIN,
			              sideStep);

		// 2) IK on top of the animation
		const Limb* limb = (ikOn && !limbs.empty()) ? &limbs[currentLimb] : nullptr;
		if (limb)
		{
			if (snapTarget)
			{
				target = glm::vec3(fit * glm::vec4(jointPosition(limb->chain[2]), 1.0f));
				snapTarget = false;
			}
			reachable = solveIK(*limb, glm::vec3(unfit * glm::vec4(target, 1.0f)));
		}

		// 3) Character: copy the pose onto its skeleton, then deform the mesh
		Character& ch = characters[currentCharacter];
		if (ch.loaded)
		{
			if (move || limb)
				retarget(ch);
			else
				for (RJoint& j : ch.rig) { j.pos = j.bind; j.rot = glm::mat3(1.0f); } // key 0: its own rest pose
			skin(ch);
		}

		// Name of what is playing, for the title
		std::string moveName = move ? move->name : std::string("bind pose");
		if (styled && move && move->style == RUN)
			moveName = female ? "run (feminine)" : "run (power sprint)";
		else if (styled && move && female && move->name != "jump")
			moveName += " (feminine)";

		// Window title shows the current state
		std::string title = "Skeleton | " + (ch.loaded ? ch.name : std::string("-")) + " | " +
		                    std::string(viewNames[viewMode]) + " | " + moveName +
		                    (paused ? " (paused)" : "") + " | IK: " +
		                    (limb ? limb->label + (reachable ? "" : " (out of reach)") : std::string("off"));
		if (title != lastTitle)
		{
			glfwSetWindowTitle(window, title.c_str());
			lastTitle = title;
		}

		// Camera
		int w, h;
		glfwGetFramebufferSize(window, &w, &h);
		if (w == 0 || h == 0) { glfwPollEvents(); continue; } // minimized
		glViewport(0, 0, w, h);

		// Control panel (left out of the screenshots). Its changes take effect next frame.
		if (!shotOut)
		{
			int winW, winH;
			glfwGetWindowSize(window, &winW, &winH);
			nk_glfw3_new_frame();
			if (showGui)
				drawGui(gui, winH, angle, distance, target, animTime, reachable);
			else
				guiWantsMouse = false;
		}

		glm::mat4 projection = glm::perspective(glm::radians(45.0f), (float)w / h, 0.01f, 100.0f);
		glm::vec3 eye(distance * sin(angle), 0.8f, distance * cos(angle));
		glm::mat4 view = glm::lookAt(eye, glm::vec3(0.0f, 0.5f, 0.0f), glm::vec3(0.0f, 1.0f, 0.0f));

		glMatrixMode(GL_PROJECTION);
		glLoadMatrixf(glm::value_ptr(projection));
		glMatrixMode(GL_MODELVIEW);

		// Draw
		glClearColor(0.12f, 0.12f, 0.15f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

		glLoadMatrixf(glm::value_ptr(view));
		drawGrid();
		if (limb)
			drawTarget(target, reachable);

		if (viewMode == VIEW_SKELETON)
		{
			glLoadMatrixf(glm::value_ptr(view * fit));
			drawSkeleton(limb);
		}
		else
		{
			// Light from the upper front, fixed to the world
			GLfloat lightDir[] = { 0.4f, 1.0f, 0.8f, 0.0f };
			GLfloat ambient[] = { 0.35f, 0.35f, 0.38f, 1.0f };
			glLightfv(GL_LIGHT0, GL_POSITION, lightDir);
			glLightModelfv(GL_LIGHT_MODEL_AMBIENT, ambient);

			if (ch.loaded)
			{
				glLoadMatrixf(glm::value_ptr(view * ch.fit));
				drawCharacter(ch, viewMode == VIEW_WEIGHTS);
				if (viewMode != VIEW_MESH)
					drawRig(ch);
			}
		}

		if (!shotOut)
			nk_glfw3_render(NK_ANTI_ALIASING_ON); // the panel, on top of the scene

		if (shotOut)
		{
			// Save the frame as a .bmp (24-bit, rows bottom-up like OpenGL)
			std::vector<unsigned char> px(w * h * 3);
			glPixelStorei(GL_PACK_ALIGNMENT, 1);
			glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, px.data());
			int rowSize = (w * 3 + 3) & ~3;
			unsigned int fileSize = 54 + rowSize * h;
			unsigned char header[54] = { 'B', 'M' };
			auto put32 = [&](int at, unsigned int v) { for (int i = 0; i < 4; i++) header[at + i] = (v >> (8 * i)) & 255; };
			put32(2, fileSize); put32(10, 54); put32(14, 40); put32(18, w); put32(22, h);
			header[26] = 1; header[28] = 24;
			std::string name = std::string(shotOut) + std::to_string(shotIndex) + ".bmp";
			std::ofstream f(name, std::ios::binary);
			f.write((const char*)header, 54);
			std::vector<unsigned char> row(rowSize, 0);
			for (int y = 0; y < h; y++)
			{
				for (int x = 0; x < w; x++)
				{
					row[x * 3 + 0] = px[(y * w + x) * 3 + 2];
					row[x * 3 + 1] = px[(y * w + x) * 3 + 1];
					row[x * 3 + 2] = px[(y * w + x) * 3 + 0];
				}
				f.write((const char*)row.data(), rowSize);
			}
			std::cout << "saved " << name << std::endl;
			if (++shotIndex >= shotTimes.size())
				glfwSetWindowShouldClose(window, true);
		}

		glfwSwapBuffers(window);
		glfwPollEvents();
	}

	nk_glfw3_shutdown();
	glfwTerminate();
	return 0;
}
