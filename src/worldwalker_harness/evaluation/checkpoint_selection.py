import argparse
import json


def _step(value):
    if type(value) is not int or value <= 0:
        raise ValueError('checkpoint step must be a positive integer')
    return value


def scheduled_step(step):
    step = _step(step)
    if step <= 1000:
        return step % 200 == 0
    if step <= 2000:
        return (step - 1000) % 400 == 0
    return (step - 1800) % 600 == 0


def select_checkpoint_steps(saved_steps, *, final_step=None):
    if final_step is not None:
        _step(final_step)
    steps = {_step(step) for step in saved_steps}
    return sorted(step for step in steps if scheduled_step(step) or step == final_step)


def main():
    parser = argparse.ArgumentParser(description='List checkpoint steps for routine evaluation')
    parser.add_argument('--steps', type=int, nargs='+', required=True,
                        help='Steps with fully saved Hugging Face checkpoints')
    parser.add_argument('--final-step', type=int,
                        help='Verified final training step; included only if its checkpoint has been saved')
    args = parser.parse_args()
    try:
        selected = select_checkpoint_steps(args.steps, final_step=args.final_step)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(selected))


if __name__ == '__main__':
    main()
