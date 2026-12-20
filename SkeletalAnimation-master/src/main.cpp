// Skeleton viewer + animation player.
//
// Loads the rigged Mixamo character with Assimp, plays its animation clips
// (idle, walk, strafe, jump, ...) and copies every pose onto two UNRIGGED
// characters (female and male, see character.hpp), which are rigged and
// skinned automatically at start-up.
//
// Two moves are made procedurally, on top of a clip, with no extra data:
//   run   = the walk clip played faster, with a forward lean and bent elbows
//   dance = the idle clip with hip sway, arm pumps and head nods; the feet are
//           kept on the floor with Inverse Kinematics (FABRIK). Female only.
//
// Joints are stored in a flat array where every parent comes before its
// children, so local -> global is one simple loop instead of a recursion.
//
// Uses old-style OpenGL (glBegin/glEnd), no shaders.
//
// Controls:
//   Left/Right arrows = orbit      Up/Down arrows = zoom      Esc = quit
//   0 = bind pose   1..6 = animation clips   7 = run   8 = dance (female only)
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

const double PI = 3.14159265358979;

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

// Converts an Assimp matrix to a glm matrix. Assimp matrices are row-major,
// glm matrices are column-major, so the matrix is transposed.
glm::mat4 toGlm(const aiMatrix4x4& m)
{
	return glm::transpose(glm::make_mat4(&m.a1));
}

// Returns the model-space position of joint i: the translation part
// (4th column) of its global matrix.
glm::vec3 jointPosition(int i)
{
	return glm::vec3(joints[i].global[3]);
}

// Returns the index of the joint with this name, or -1 if there is none.
int findJoint(const std::string& name)
{
	for (int i = 0; i < (int)joints.size(); i++)
		if (joints[i].name == name)
			return i;
	return -1;
}

// Forward kinematics: recomputes every joint's global matrix from the local ones.
// Because the array is in parent-before-child order, one loop is enough.
void updateGlobals()
{
	for (Joint& j : joints)
	{
		glm::mat4 parentGlobal = j.parent < 0 ? glm::mat4(1.0f) : joints[j.parent].global;
		j.global = parentGlobal * j.pre * j.local;
	}
}

// Walks Assimp's node tree and fills `joints`. Only nodes that are real bones
// (they move mesh vertices) become joints; the transforms of the other nodes
// in between are collected in `accum` and stored as the joint's `pre` matrix.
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

// Loads the Mixamo model file and builds its skeleton in the bind pose.
// Returns false if the file could not be read or has no bones.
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
// Animation clips (keyframes from the Mixamo files)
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

// Loads the keyframes of an animation file and adds them to `clips`.
// Channels for nodes that are not joints of our skeleton are skipped.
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
				continue;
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

// Finds the last key whose time is <= t. Returns its index, and in `f` the
// blend factor (0..1) toward the next key.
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

// Position or scale keys at time t, linearly interpolated.
glm::vec3 sampleVec(const std::vector<aiVectorKey>& keys, double t)
{
	float f;
	int k = findKey(keys, t, f);
	glm::vec3 a(keys[k].mValue.x, keys[k].mValue.y, keys[k].mValue.z);
	if (k + 1 >= (int)keys.size())
		return a;
	glm::vec3 b(keys[k + 1].mValue.x, keys[k + 1].mValue.y, keys[k + 1].mValue.z);
	return glm::mix(a, b, f);
}

// Rotation keys at time t, spherically interpolated (slerp).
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
	return glm::slerp(a, b, f);
}

// Sets every joint's local transform from the clip at time `seconds` (the clip
// loops), then updates the global matrices. clip == -1 means the bind pose.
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
// Helpers to change one joint "by hand" (used by IK and the procedural moves)
// ---------------------------------------------------------------------------

// Gives joint j a new model-space transform. It is stored as a local
// transform, so all its children follow along.
void setGlobal(int j, const glm::mat4& newGlobal)
{
	glm::mat4 parentGlobal = joints[j].parent < 0 ? glm::mat4(1.0f) : joints[joints[j].parent].global;
	joints[j].local = glm::inverse(parentGlobal * joints[j].pre) * newGlobal;
	updateGlobals();
}

// Rotates joint j around its own position, about a model-space axis.
void rotateAbout(int j, const glm::vec3& axis, float angle)
{
	if (j < 0 || angle == 0.0f)
		return;
	glm::vec3 pivot = jointPosition(j);
	setGlobal(j, glm::translate(glm::mat4(1.0f), pivot) * glm::rotate(glm::mat4(1.0f), angle, glm::normalize(axis)) *
	             glm::translate(glm::mat4(1.0f), -pivot) * joints[j].global);
}

// Rotates joint j by `angle`, in the direction that turns `from` toward `to`.
void turnToward(int j, const glm::vec3& from, const glm::vec3& to, float angle)
{
	glm::vec3 axis = glm::cross(from, to);
	if (glm::length(axis) > 1e-6f)
		rotateAbout(j, axis, angle);
}

// Moves joint j (and its children) by an offset in model space.
void moveJoint(int j, const glm::vec3& offset)
{
	if (j >= 0)
		setGlobal(j, glm::translate(glm::mat4(1.0f), offset) * joints[j].global);
}

// Returns the rotation (as a matrix) that turns direction a into direction b.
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

// Body directions in model space, measured from the bind pose at start-up.
glm::vec3 upDir(0, 1, 0), fwdDir(0, 0, 1), leftDir(1, 0, 0);
float modelHeight = 1.0f; // skeleton height in the file's units

// ---------------------------------------------------------------------------
// Inverse Kinematics: FABRIK (Forward And Backward Reaching IK)
// ---------------------------------------------------------------------------
//
// Used by the dance to keep the feet on the floor while the hips move.
// A limb is a chain of 3 joints: root (hip), middle (knee) and end (foot).
// Given a target for the end joint, FABRIK finds new joint positions that keep
// every bone length and put the end on the target:
//   backward pass: put the end on the target, pull the others after it
//   forward pass:  put the root back where it was, push the others after it
// Repeating both passes a few times converges very quickly.
// The new positions are then turned back into joint ROTATIONS, so the result
// is a normal skeleton pose (children such as the toes follow along).

struct Limb
{
	std::string label;
	int chain[3];   // root, middle, end
	glm::vec3 pole; // direction the middle joint should bend toward (knees forward)
};

std::vector<Limb> limbs;

// Adds a limb, built from its end joint: the root and middle joints are its
// grandparent and parent.
void addLimb(const std::string& label, const std::string& endJoint, const glm::vec3& pole)
{
	int end = findJoint(endJoint);
	if (end < 0 || joints[end].parent < 0 || joints[joints[end].parent].parent < 0)
		return;
	int mid = joints[end].parent;
	limbs.push_back({ label, { joints[mid].parent, mid, end }, pole });
}

// Returns the limb with this label, or nullptr.
const Limb* findLimb(const std::string& label)
{
	for (const Limb& l : limbs)
		if (l.label == label)
			return &l;
	return nullptr;
}

// Rotates joint j (and all its children) around its own position so that the
// direction to its child goes from `from` to `to`.
void rotateJoint(int j, const glm::vec3& from, const glm::vec3& to)
{
	glm::vec3 pivot = jointPosition(j);
	setGlobal(j, glm::translate(glm::mat4(1.0f), pivot) * rotationBetween(from, to) *
	             glm::translate(glm::mat4(1.0f), -pivot) * joints[j].global);
}

// Bends the limb so its end joint reaches `target` (model space).
// If the target is too far away, the limb is stretched straight toward it.
void solveIK(const Limb& limb, const glm::vec3& target)
{
	const int* c = limb.chain;
	glm::vec3 p[3] = { jointPosition(c[0]), jointPosition(c[1]), jointPosition(c[2]) };
	float len[2] = { glm::distance(p[0], p[1]), glm::distance(p[1], p[2]) };
	glm::vec3 root = p[0];

	if (glm::distance(root, target) > len[0] + len[1])
	{
		// Out of reach: stretch the limb straight toward the target.
		glm::vec3 dir = glm::normalize(target - root);
		p[1] = root + dir * len[0];
		p[2] = p[1] + dir * len[1];
	}
	else
	{
		// Start from a guess bent toward the pole, so knees bend the natural way.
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
}

// ---------------------------------------------------------------------------
// Moves: the clips, plus two procedural moves built on top of a clip
// ---------------------------------------------------------------------------

enum Style { PLAIN, RUN, DANCE };

struct Move
{
	std::string name;
	int clip;    // base clip
	float speed; // playback speed of the base clip
	Style style; // what is added on top of it
};

std::vector<Move> moves;

struct Body // joints the procedural moves need (-1 if missing)
{
	int hips, spine, head, lArm, rArm, lFore, rFore, lHand, rHand;
} body;

// Run: the walk clip (played faster) plus a forward lean, elbows bent to
// ~90 degrees and a bounce of the hips twice per cycle (once per stride).
void applyRun(double seconds, const Clip& c)
{
	double phase = std::fmod(seconds * c.ticksPerSecond, c.duration) / c.duration; // 0..1 per cycle
	moveJoint(body.hips, upDir * (0.025f * modelHeight * (float)std::fabs(std::sin(2.0 * PI * phase))));
	turnToward(body.spine, upDir, fwdDir, glm::radians(15.0f));
	turnToward(body.lFore, -upDir, fwdDir, glm::radians(80.0f));
	turnToward(body.rFore, -upDir, fwdDir, glm::radians(80.0f));
}

// Dance (120 bpm) on top of the idle clip: the hips sway, bounce on every beat
// and twist, the spine bends against the hips, the arms pump in turn and the
// head nods. The feet are pinned to the floor with IK, so the knees bend by
// themselves when the hips go down.
void applyDance(double seconds)
{
	float b = (float)(2.0 * PI * seconds); // one full left-right sway per second
	float s = std::sin(b);
	const Limb* lFoot = findLimb("left foot");
	const Limb* rFoot = findLimb("right foot");
	glm::vec3 lFootPos = lFoot ? jointPosition(lFoot->chain[2]) : glm::vec3(0);
	glm::vec3 rFootPos = rFoot ? jointPosition(rFoot->chain[2]) : glm::vec3(0);

	// Hips: down on every beat, side to side, and a twist
	float bounce = 0.04f * modelHeight * (0.5f - 0.5f * std::cos(2.0f * b));
	moveJoint(body.hips, -upDir * bounce + leftDir * (0.03f * modelHeight * s));
	rotateAbout(body.hips, upDir, glm::radians(15.0f) * s);
	rotateAbout(body.spine, fwdDir, glm::radians(8.0f) * s);

	// Arms go up and down in turn, forearms bent upward
	turnToward(body.lArm, -upDir, leftDir, glm::radians(75.0f + 55.0f * s));
	turnToward(body.rArm, -upDir, -leftDir, glm::radians(75.0f - 55.0f * s));
	if (body.lFore >= 0 && body.lHand >= 0)
		turnToward(body.lFore, jointPosition(body.lHand) - jointPosition(body.lFore), upDir, glm::radians(50.0f));
	if (body.rFore >= 0 && body.rHand >= 0)
		turnToward(body.rFore, jointPosition(body.rHand) - jointPosition(body.rFore), upDir, glm::radians(50.0f));

	// Head nods twice per sway
	rotateAbout(body.head, glm::cross(upDir, fwdDir), glm::radians(10.0f) * std::sin(2.0f * b));

	// Keep the feet planted where they were before the hips moved
	if (lFoot) solveIK(*lFoot, lFootPos);
	if (rFoot) solveIK(*rFoot, rFootPos);
}

// The two unrigged characters: auto-rig, skin weights, retargeting, skinning
#include "character.hpp"

Character characters[2]; // 0 = female, 1 = male
int currentCharacter = 0;

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

// Draws the floor: a 2 x 2 grid of grey lines at y = 0.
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

// Draws the Mixamo skeleton: white lines for bones, red dots for joints.
void drawSkeleton()
{
	glLineWidth(3.0f);
	glColor3f(1.0f, 1.0f, 1.0f);
	glBegin(GL_LINES);
	for (int i = 0; i < (int)joints.size(); i++)
	{
		if (joints[i].parent < 0)
			continue;
		glVertex3fv(glm::value_ptr(jointPosition(joints[i].parent)));
		glVertex3fv(glm::value_ptr(jointPosition(i)));
	}
	glEnd();

	glPointSize(7.0f);
	glColor3f(1.0f, 0.3f, 0.3f);
	glBegin(GL_POINTS);
	for (int i = 0; i < (int)joints.size(); i++)
		glVertex3fv(glm::value_ptr(jointPosition(i)));
	glEnd();
}

// ---------------------------------------------------------------------------
// State changed by the keyboard and the control panel
// ---------------------------------------------------------------------------

int currentMove = -1;  // index in `moves`, -1 = bind pose
double animTime = 0.0; // seconds since the current move started

// What is drawn (key M)
enum View { VIEW_MESH, VIEW_MESH_BONES, VIEW_WEIGHTS, VIEW_SKELETON, VIEW_COUNT };
const char* viewNames[] = { "mesh", "mesh + bones", "skin weights", "mixamo skeleton" };
int viewMode = VIEW_SKELETON;

bool showGui = true; // the control panel (key H)

// True if move m can be played by the current character: the dance is
// for the female only.
bool moveAllowed(int m)
{
	if (m < 0)
		return true; // bind pose
	bool female = currentCharacter == 0 && characters[0].loaded;
	return moves[m].style != DANCE || female;
}

// Starts move m from its beginning (-1 = bind pose), if this character can play it.
void selectMove(int m)
{
	if (m >= (int)moves.size() || !moveAllowed(m))
		return;
	currentMove = m;
	animTime = 0.0;
}

// Switches to character i. If the male is chosen while the female is
// dancing, he goes back to the idle clip.
void selectCharacter(int i)
{
	if (!characters[i].loaded)
		return;
	currentCharacter = i;
	if (!moveAllowed(currentMove))
		selectMove(0);
}

// GLFW key callback: one action per key press.
void onKey(GLFWwindow* window, int key, int, int action, int)
{
	if (action != GLFW_PRESS)
		return;
	if (key == GLFW_KEY_ESCAPE) glfwSetWindowShouldClose(window, true);
	if (key == GLFW_KEY_0) selectMove(-1);
	if (key >= GLFW_KEY_1 && key <= GLFW_KEY_9) selectMove(key - GLFW_KEY_1);
	if (key == GLFW_KEY_M) viewMode = (viewMode + 1) % VIEW_COUNT;
	if (key == GLFW_KEY_G) selectCharacter(1 - currentCharacter);
	if (key == GLFW_KEY_H) showGui = !showGui;
}

// ---------------------------------------------------------------------------
// Control panel (Nuklear). Everything on it can also be done with the keys.
// ---------------------------------------------------------------------------

bool guiWantsMouse = false; // the mouse is over the panel or using one of its widgets
float wheelTicks = 0.0f;    // mouse wheel turns not used by the panel: camera zoom

// GLFW scroll callback: the wheel scrolls the panel when the mouse is over
// it, and otherwise zooms the camera (collected in wheelTicks).
void onScroll(GLFWwindow* window, double xoff, double yoff)
{
	nk_gflw3_scroll_callback(window, xoff, yoff);
	if (!guiWantsMouse)
		wheelTicks += (float)yoff;
}

// Draws a blue section title on the panel.
void section(nk_context* ctx, const char* title)
{
	nk_layout_row_dynamic(ctx, 22, 1);
	nk_label_colored(ctx, title, NK_TEXT_LEFT, nk_rgb(120, 180, 255));
}

// Builds the control panel for this frame: character, view, animation and
// camera. `angle` and `distance` are the camera's orbit angle and distance.
void drawGui(nk_context* ctx, int winHeight, float& angle, float& distance)
{
	// Initial size only: the panel can then be moved, resized and collapsed
	float panelHeight = (float)glm::min(winHeight - 20, 560);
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
				if (characters[i].loaded && nk_option_label(ctx, characters[i].name.c_str(), currentCharacter == i)
				    && currentCharacter != i)
					selectCharacter(i);
		}

		section(ctx, "View");
		nk_layout_row_dynamic(ctx, 24, 1);
		viewMode = nk_combo(ctx, viewNames, VIEW_COUNT, viewMode, 22, nk_vec2(230, 120));

		// Animation: one radio button per move this character can play
		section(ctx, "Animation");
		nk_layout_row_dynamic(ctx, 22, 2);
		if (nk_option_label(ctx, "bind pose", currentMove == -1) && currentMove != -1)
			selectMove(-1);
		for (int i = 0; i < (int)moves.size(); i++)
			if (moveAllowed(i) && nk_option_label(ctx, moves[i].name.c_str(), currentMove == i) && currentMove != i)
				selectMove(i);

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
// Start-up
// ---------------------------------------------------------------------------

// Returns where a resource file is: in a "res" folder next to the exe if there
// is one (a packaged copy you can move anywhere), otherwise the project path
// that CMake compiled in.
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

// Measures which way the Mixamo skeleton faces (toes point forward, left arm
// points left) and finds the joints the procedural moves use.
void setupBody()
{
	int lFoot = findJoint("LeftFoot"), lToe = findJoint("LeftToeBase");
	int lArm = findJoint("LeftArm"), rArm = findJoint("RightArm");
	if (lFoot >= 0 && lToe >= 0)
	{
		glm::vec3 f = jointPosition(lToe) - jointPosition(lFoot);
		f.y = 0.0f;
		if (glm::length(f) > 1e-6f) fwdDir = glm::normalize(f);
	}
	if (lArm >= 0 && rArm >= 0)
	{
		glm::vec3 l = jointPosition(lArm) - jointPosition(rArm);
		l.y = 0.0f;
		if (glm::length(l) > 1e-6f) leftDir = glm::normalize(l);
	}
	body = { findJoint("Hips"), findJoint("Spine1"), findJoint("Head"), lArm, rArm,
	         findJoint("LeftForeArm"), findJoint("RightForeArm"), findJoint("LeftHand"), findJoint("RightHand") };

	// IK limbs for the dance: knees bend forward
	addLimb("left foot", "LeftFoot", fwdDir);
	addLimb("right foot", "RightFoot", fwdDir);
}

int main()
{
	// 1) The Mixamo skeleton and its clips (keys 1..6), then run and dance (keys 7, 8)
	std::string modelPath = resourcePath(MODEL_PATH, "res/aj/aj.dae");
	if (!loadSkeleton(modelPath))
		return -1;

	std::string res = modelPath.substr(0, modelPath.find_last_of("\\/")); // the clips sit next to the model
	loadClip(res + "/breathing_idle.dae", "idle");
	loadClip(res + "/walking.dae", "walk");
	loadClip(res + "/walking_backwards.dae", "walk back");
	loadClip(res + "/left_strafe_walking.dae", "strafe left");
	loadClip(res + "/right_strafe_walking.dae", "strafe right");
	loadClip(res + "/jump.dae", "jump");
	for (int i = 0; i < (int)clips.size(); i++)
		moves.push_back({ clips[i].name, i, 1.0f, PLAIN });
	if (clips.size() > 1)
		moves.push_back({ "run", 1, 1.7f, RUN });   // built on the walk clip
	if (!clips.empty())
		moves.push_back({ "dance", 0, 1.0f, DANCE }); // built on the idle clip

	setupBody();

	// Fit the skeleton to a height of 1 with its feet on the floor (y = 0),
	// so it doesn't matter what units the file uses.
	glm::vec3 lo = jointPosition(0), hi = lo;
	for (int i = 0; i < (int)joints.size(); i++)
	{
		lo = glm::min(lo, jointPosition(i));
		hi = glm::max(hi, jointPosition(i));
	}
	modelHeight = hi.y - lo.y;
	glm::mat4 fit = glm::scale(glm::mat4(1.0f), glm::vec3(1.0f / modelHeight)) *
	                glm::translate(glm::mat4(1.0f), glm::vec3(-(lo.x + hi.x) / 2, -lo.y, -(lo.z + hi.z) / 2));

	// 2) The two unrigged characters (the Mixamo skeleton is still in its rest pose here)
	setupSourceRestPose();
	setupCharacter(characters[0], "female", resourcePath(FEMALE_PATH, "res/female/female.glb"));
	setupCharacter(characters[1], "male", resourcePath(MALE_PATH, "res/male/male.glb"));
	if (!characters[0].loaded && characters[1].loaded)
		currentCharacter = 1;
	if (characters[0].loaded || characters[1].loaded)
		viewMode = VIEW_MESH;

	// 3) Window and control panel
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

	// Nuklear takes the mouse buttons, text and wheel; the wheel goes through
	// onScroll so it can also zoom the camera
	nk_context* gui = nk_glfw3_init(window, NK_GLFW3_INSTALL_CALLBACKS);
	nk_font_atlas* atlas;
	nk_glfw3_font_stash_begin(&atlas);
	nk_font* font = nk_font_atlas_add_default(atlas, 16.0f, nullptr);
	nk_glfw3_font_stash_end();
	nk_style_set_font(gui, &font->handle);
	// Selected radio buttons in blue, so the choice stands out
	nk_color accent = nk_rgb(120, 180, 255);
	gui->style.option.cursor_normal = gui->style.option.cursor_hover = nk_style_item_color(accent);
	glfwSetScrollCallback(window, onScroll);
	// The panel reads the mouse buttons once per frame: keep a quick click
	// (press + release between two frames) from being missed
	glfwSetInputMode(window, GLFW_STICKY_MOUSE_BUTTONS, GLFW_TRUE);

	glEnable(GL_DEPTH_TEST);
	uploadTexture(characters[0]);
	uploadTexture(characters[1]);

	float angle = 0.0f;    // camera orbit angle around the character
	float distance = 2.5f; // camera distance
	std::string lastTitle;
	double lastTime = glfwGetTime();
	bool dragging = false, wasMouseDown = false; // mouse orbit
	double lastMouseX = 0.0;

	// 4) Main loop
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

		// Animation: pose from the clip (or the bind pose), plus the
		// procedural layer for run / dance
		animTime += dt;
		const Move* move = currentMove < 0 ? nullptr : &moves[currentMove];
		double clipTime = animTime * (move ? move->speed : 1.0f);
		applyPose(move ? move->clip : -1, clipTime);
		if (move && move->style == RUN)   applyRun(clipTime, clips[move->clip]);
		if (move && move->style == DANCE) applyDance(animTime);

		// Character: copy the pose onto its skeleton, then deform the mesh
		Character& ch = characters[currentCharacter];
		if (ch.loaded)
		{
			if (move)
				retarget(ch);
			else
				for (RJoint& j : ch.rig) { j.pos = j.bind; j.rot = glm::mat3(1.0f); } // bind pose: its own rest pose
			skin(ch);
		}

		// Window title shows the current state
		std::string title = "Skeleton | " + (ch.loaded ? ch.name : std::string("-")) + " | " +
		                    viewNames[viewMode] + " | " + (move ? move->name : std::string("bind pose"));
		if (title != lastTitle)
		{
			glfwSetWindowTitle(window, title.c_str());
			lastTitle = title;
		}

		int w, h;
		glfwGetFramebufferSize(window, &w, &h);
		if (w == 0 || h == 0) { glfwPollEvents(); continue; } // minimized
		glViewport(0, 0, w, h);

		// Control panel. Its changes take effect next frame.
		int winW, winH;
		glfwGetWindowSize(window, &winW, &winH);
		nk_glfw3_new_frame();
		if (showGui)
			drawGui(gui, winH, angle, distance);
		else
			guiWantsMouse = false;

		// Camera: orbits around the character, looking at its middle
		glm::mat4 projection = glm::perspective(glm::radians(45.0f), (float)w / h, 0.01f, 100.0f);
		glm::vec3 eye(distance * sin(angle), 0.8f, distance * cos(angle));
		glm::mat4 view = glm::lookAt(eye, glm::vec3(0.0f, 0.5f, 0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
		glMatrixMode(GL_PROJECTION);
		glLoadMatrixf(glm::value_ptr(projection));
		glMatrixMode(GL_MODELVIEW);

		// Draw the scene
		glClearColor(0.12f, 0.12f, 0.15f, 1.0f);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		glLoadMatrixf(glm::value_ptr(view));
		drawGrid();

		if (viewMode == VIEW_SKELETON)
		{
			glLoadMatrixf(glm::value_ptr(view * fit));
			drawSkeleton();
		}
		else if (ch.loaded)
		{
			// Light from the upper front, fixed to the world
			GLfloat lightDir[] = { 0.4f, 1.0f, 0.8f, 0.0f };
			GLfloat ambient[] = { 0.35f, 0.35f, 0.38f, 1.0f };
			glLightfv(GL_LIGHT0, GL_POSITION, lightDir);
			glLightModelfv(GL_LIGHT_MODEL_AMBIENT, ambient);

			glLoadMatrixf(glm::value_ptr(view * ch.fit));
			drawCharacter(ch, viewMode == VIEW_WEIGHTS);
			if (viewMode != VIEW_MESH)
				drawRig(ch);
		}

		nk_glfw3_render(NK_ANTI_ALIASING_ON); // the panel, on top of the scene
		glfwSwapBuffers(window);
		glfwPollEvents();
	}

	nk_glfw3_shutdown();
	glfwTerminate();
	return 0;
}
