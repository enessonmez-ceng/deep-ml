def effect(paths):
    # paths: every route from the input to the output,
    #        each a list of its stages' rates, in order
    # return how much the output moves per 1 unit of nudge at the input
    effect = 0

    for path in paths:
        eff = 1
        for p in path:
            eff *= p
        effect += eff
    return effect
