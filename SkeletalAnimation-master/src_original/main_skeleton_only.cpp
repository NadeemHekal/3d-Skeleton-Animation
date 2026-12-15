// Minimal skeleton viewer.
//
// Loads a rigged character with Assimp and draws ONLY its skeleton:
// white lines for bones, red dots for joints.
// No mesh, textures, lighting, shadows or shaders: it uses old-style OpenGL
// (glBegin/glEnd) so all the code is about the skeleton itself.
//
// Controls: Left/Right arrows = orbit, Up/Down arrows = zoom, Esc = quit.

#include <GLFW/glfw3.h> // also includes the system's <GL/gl.h>

#include <assimp/Importer.hpp>
#include <assimp/scene.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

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
	int parent;       // index of the parent joint in `joints`, -1 for the root
	glm::mat4 local;  // transform relative to the parent (read from the file)
	glm::mat4 global; // transform in model space = parent.global * local
};

std::vector<Joint> joints;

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

// Walk Assimp's node tree. Every node has a transform relative to its parent;
// multiplying down the tree gives each node's global transform.
// Only nodes that are real bones (they move mesh vertices) become joints.
void buildSkeleton(const aiNode* node, const std::set<std::string>& boneNames,
                   int parentJoint, const glm::mat4& parentGlobal, int depth)
{
	glm::mat4 local = toGlm(node->mTransformation);
	glm::mat4 global = parentGlobal * local;

	int thisJoint = parentJoint;
	std::string name = node->mName.C_Str();

	if (boneNames.count(name))
	{
		joints.push_back({ name, parentJoint, local, global });
		thisJoint = (int)joints.size() - 1;

		// Print the hierarchy so you can see the tree structure
		std::cout << std::string(depth * 2, ' ') << name << "\n";
		depth++;
	}

	for (unsigned int i = 0; i < node->mNumChildren; i++)
		buildSkeleton(node->mChildren[i], boneNames, thisJoint, global, depth);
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
	std::cout << joints.size() << " joints\n";
	return !joints.empty();
}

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

void drawSkeleton()
{
	// Bones: a line from each joint to its parent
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

	// Joints: a dot at each joint
	glPointSize(7.0f);
	glColor3f(1.0f, 0.3f, 0.3f);
	glBegin(GL_POINTS);
	for (int i = 0; i < (int)joints.size(); i++)
		glVertex3fv(glm::value_ptr(jointPosition(i)));
	glEnd();
}

// ---------------------------------------------------------------------------

int main()
{
	if (!loadSkeleton(MODEL_PATH))
		return -1;

	// Fit the skeleton to a height of 1 with its feet on the floor (y = 0),
	// so it doesn't matter what units the file uses.
	glm::vec3 lo = jointPosition(0), hi = lo;
	for (int i = 0; i < (int)joints.size(); i++)
	{
		lo = glm::min(lo, jointPosition(i));
		hi = glm::max(hi, jointPosition(i));
	}
	float height = hi.y - lo.y;
	glm::mat4 fit = glm::scale(glm::mat4(1.0f), glm::vec3(1.0f / height)) *
	                glm::translate(glm::mat4(1.0f), glm::vec3(-(lo.x + hi.x) / 2, -lo.y, -(lo.z + hi.z) / 2));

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
	glEnable(GL_DEPTH_TEST);

	float angle = 0.0f;    // orbit angle around the skeleton
	float distance = 2.5f; // camera distance
	double lastTime = glfwGetTime();

	while (!glfwWindowShouldClose(window))
	{
		double now = glfwGetTime();
		float dt = (float)(now - lastTime);
		lastTime = now;

		// Input
		if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) glfwSetWindowShouldClose(window, true);
		if (glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS)  angle -= 1.5f * dt;
		if (glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) angle += 1.5f * dt;
		if (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS)    distance = glm::max(0.5f, distance - 2.0f * dt);
		if (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS)  distance += 2.0f * dt;

		// Camera
		int w, h;
		glfwGetFramebufferSize(window, &w, &h);
		if (w == 0 || h == 0) { glfwPollEvents(); continue; } // minimized
		glViewport(0, 0, w, h);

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

		glLoadMatrixf(glm::value_ptr(view * fit));
		drawSkeleton();

		glfwSwapBuffers(window);
		glfwPollEvents();
	}

	glfwTerminate();
	return 0;
}
