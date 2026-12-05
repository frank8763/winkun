"""Check the seed-2 consequence on the independent W-prime PPO batch."""

from joint_feasibility import main


if __name__ == "__main__":
    main(finite_box=True, training_seed2=True, independent_stress=True)
