import numpy as np


""" Agents take actions in an environment.

All agents should inherit from the Agent class and work from there.
"""


def random_argmax(vector):
	"""Helper function to select argmax at random... not just first one."""
	index = np.random.choice(np.where(vector == vector.max())[0])
	return index


##############################################################################


class Agent(object):
	"""Base class for all bandit agents."""
	def __init__(self):
		"""Initialize the agent."""
		pass

	def update_observation(self, observation, action, reward):
		"""Add an observation to the records."""
		pass

	def pick_action(self, observation):
		"""Select an action based upon the policy + observation."""
		pass

##############################################################################

"""Finite bandit agents."""

_SMALL_NUMBER = 1e-10
##############################################################################


class FiniteBernoulliBanditEpsilonGreedy(Agent):
	"""Simple agent made for finite armed bandit problems."""

	def __init__(self, arms, n_action, a0=1, b0=1, epsilon=0.0):
		self.n_arm = len(arms)
		self.n_action = n_action
		self.epsilon = epsilon
		self.prior_success = np.array(arms["ts_a"].to_list())
		self.prior_failure = np.array(arms["ts_b"].to_list())
		self.case_number = arms["case_number"].to_list()
	
	def set_prior(self, prior_success, prior_failure):
		# Overwrite the default prior
		self.prior_success = np.array(prior_success)
		self.prior_failure = np.array(prior_failure)

	def get_posterior_mean(self):
		return self.prior_success / (self.prior_success + self.prior_failure)

	def get_posterior_sample(self):
		return np.random.beta(self.prior_success, self.prior_failure)

	def update_observation(self, observation, action, reward):
		# Naive error checking for compatibility with environment
		assert observation == self.n_arm
		if np.isclose(reward, 1):
			self.prior_success[action] += 1
		elif np.isclose(reward, 0):
			self.prior_failure[action] += 1
		else:
			raise ValueError('Rewards should be 0 or 1 in Bernoulli Bandit')
   
	def pick_action(self, observation):
		"""Take random action prob epsilon, else be greedy."""
		if np.random.rand() < self.epsilon:
			action = np.random.randint(self.n_arm)
		else:
			posterior_means = self.get_posterior_mean()
			# action = random_argmax(posterior_means)
			actions = np.argpartition(posterior_means, -self.n_action)[-self.n_action:]

		return actions
	
	def add_arm(self, case_number, a0=1, b0=1):
		'''Adds a new arm to the bandit.'''
		self.n_arm += 1
		self.prior_success = np.append(self.prior_success,a0)
		self.prior_failure = np.append(self.prior_failure,b0)
		self.case_number.append(case_number)
	
	def get_observation(self, actions):
		observations = []
		for action in actions:
			observations.append([self.prior_success[action],self.prior_failure[action]])
		return observations
			

##############################################################################


class FiniteBernoulliBanditTS(FiniteBernoulliBanditEpsilonGreedy):
	"""Thompson sampling on finite armed bandit."""
	def pick_action(self, observation=None):
		sampled_means = self.get_posterior_sample()
		ranked_actions = np.argsort(sampled_means)[::-1]  # Sort actions by descending sampled means
		unique_case_numbers = set()
		selected_actions = []
		for action in ranked_actions:
			if len(selected_actions) >= self.n_action:
				break  # Stop if we've selected enough actions
			case_number = self.case_number[action]
			if case_number not in unique_case_numbers:
				unique_case_numbers.add(case_number)
				selected_actions.append(action)
		return selected_actions
	
	def add_arm(self, case_number, a0=1, b0=1) -> None:  # type: ignore[misc]
		"""Adds a new arm to the bandit with specified prior parameters."""
		super().add_arm(case_number, a0, b0)  # Call the parent class method to add the arm
  
	def update_observation(self, actions, reward_a, reward_b):
		# Naive error checking for compatibility with environment
		# assert observation == self.n_arm
		if isinstance(actions, int):
			actions = [actions]
		for action in actions:
			self.prior_success[action] += reward_a
			self.prior_failure[action] += reward_b


##############################################################################


class FiniteBernoulliBanditBootstrap(FiniteBernoulliBanditTS):
	"""Bootstrapped Thompson sampling on finite armed bandit."""

	def get_posterior_sample(self):
		"""Use bootstrap resampling instead of posterior sample."""
		total_tries = self.prior_success + self.prior_failure
		prob_success = self.prior_success / total_tries
		boot_sample = np.random.binomial(total_tries, prob_success) / total_tries
		return boot_sample

##############################################################################


class FiniteBernoulliBanditLaplace(FiniteBernoulliBanditTS):
	"""Laplace Thompson sampling on finite armed bandit."""

	def get_posterior_sample(self):
		"""Gaussian approximation to posterior density (match moments)."""
		(a, b) = (self.prior_success + 1e-6 - 1, self.prior_failure + 1e-6 - 1)
		# The modes are not well defined unless alpha, beta > 1
		assert np.all(a > 0)
		assert np.all(b > 0)
		mode = a / (a + b)
		hessian = a / mode + b / (1 - mode)
		laplace_sample = mode + np.sqrt(1 / hessian) * np.random.randn(self.n_arm)
		return laplace_sample

##############################################################################


class DriftingFiniteBernoulliBanditTS(FiniteBernoulliBanditTS):
	"""Thompson sampling on finite armed bandit."""

	def __init__(self, n_arm, a0=1, b0=1, gamma=0.01):
		self.n_arm = n_arm
		self.a0 = a0
		self.b0 = b0
		self.prior_success = np.array([a0 for arm in range(n_arm)])
		self.prior_failure = np.array([b0 for arm in range(n_arm)])
		self.gamma = gamma

	def update_observation(self, observation, action, reward):
		# Naive error checking for compatibility with environment
		assert observation == self.n_arm

		# All values decay slightly, observation updated
		self.prior_success = self.prior_success * (
				1 - self.gamma) + self.a0 * self.gamma
		self.prior_failure = self.prior_failure * (
				1 - self.gamma) + self.b0 * self.gamma
		self.prior_success[action] += reward
		self.prior_failure[action] += 1 - reward

##############################################################################
class FiniteBernoulliBanditLangevin(FiniteBernoulliBanditTS):
	'''Langevin method for approximate posterior sampling.'''
	
	def __init__(self,n_arm, step_count=100,step_size=0.01,a0=1, b0=1, epsilon=0.0):
		FiniteBernoulliBanditTS.__init__(self,n_arm, a0, b0, epsilon)
		self.step_count = step_count
		self.step_size = step_size
	
	def project(self,x):
		'''projects the vector x onto [_SMALL_NUMBER,1-_SMALL_NUMBER] to prevent
		numerical overflow.'''
		return np.minimum(1-_SMALL_NUMBER,np.maximum(x,_SMALL_NUMBER))
	
	def compute_gradient(self,x):
		grad = (self.prior_success-1)/x - (self.prior_failure-1)/(1-x)
		return grad
		
	def compute_preconditioners(self,x):
		second_derivatives = (self.prior_success-1)/(x**2) + (self.prior_failure-1)/((1-x)**2)
		second_derivatives = np.maximum(second_derivatives,_SMALL_NUMBER)
		preconditioner = np.diag(1/second_derivatives)
		preconditioner_sqrt = np.diag(1/np.sqrt(second_derivatives))
		return preconditioner,preconditioner_sqrt
		
	def get_posterior_sample(self):
				
		(a, b) = (self.prior_success + 1e-6 - 1, self.prior_failure + 1e-6 - 1)
		# The modes are not well defined unless alpha, beta > 1
		assert np.all(a > 0)
		assert np.all(b > 0)
		x_map = a / (a + b)
		x_map = self.project(x_map)
		
		preconditioner, preconditioner_sqrt=self.compute_preconditioners(x_map)
	 
		x = x_map
		for i in range(self.step_count):
			g = self.compute_gradient(x)
			scaled_grad = preconditioner.dot(g)
			scaled_noise= preconditioner_sqrt.dot(np.random.randn(self.n_arm)) 
			x = x + self.step_size*scaled_grad + np.sqrt(2*self.step_size)*scaled_noise
			x = self.project(x)
			
		return x