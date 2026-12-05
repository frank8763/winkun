"""Polish the independent W-prime solve with its original constraints."""

from joint_feasibility import main


if __name__ == "__main__":
    main(finite_box=True, training_seed2=True, independent_stress=True, working_set_polish=True)
