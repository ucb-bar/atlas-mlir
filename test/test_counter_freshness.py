"""Counter reads must belong to this iteration of a natural loop."""
import unittest


class CounterFreshnessTest(unittest.TestCase):
    def test_counter_freshness_distinguishes_dynamic_iterations_with_equal_writer_sets(self):
        from atlas_test_fixtures.restoration_budget import _fresh_counter_read, _natural_loops
        # Equal global {seed,update} writer IDs do not distinguish a load made
        # in an enclosing iteration from the current inner-header read.
        graph={0:[1],1:[2,4],2:[3],3:[1],4:[]}
        restores={10:(100,1,7),20:(200,0,7),30:(300,2,7)}
        effects={0:[('restore',200,7,20)],1:[('restore',100,7,10)],
                 2:[('restore',300,7,30)],3:[('save',400,7,50)],4:[]}
        members={1,2,3}
        self.assertFalse(_fresh_counter_read(1,members,10,20,restores=restores,effects=effects,successors=graph))
        self.assertTrue(_fresh_counter_read(1,members,10,30,restores=restores,effects=effects,successors=graph))
        effects[1].insert(0,('save',600,7,70))
        self.assertFalse(_fresh_counter_read(1,members,10,30,restores=restores,effects=effects,successors=graph))
        effects[1].pop(0)
        effects[2].insert(0,('save',500,7,60))
        self.assertFalse(_fresh_counter_read(1,members,10,30,restores=restores,effects=effects,successors=graph))
        # A nested body can execute the same update writer twice before
        # returning to the outer header. With step2^31, those two writes wrap
        # its counter back to zero despite identical global writer ID sets.
        nested={0:[1],1:[2,6],2:[3],3:[4,5],4:[3],5:[1],6:[]}
        nested_effects={block:[] for block in nested}
        nested_effects[1]=[('restore',100,7,10)]
        nested_effects[4]=[('restore',300,7,30),('save',400,7,50)]
        nested_restores={10:(100,1,7),30:(300,4,7)}
        self.assertFalse(_fresh_counter_read(1,{1,2,3,4,5},10,30,restores=nested_restores,
                                            effects=nested_effects,successors=nested))
        # Two entries into a cycle have no natural header. Dropping certified
        # backedges must expose it as an uncounted cycle and fail closed.
        with self.assertRaisesRegex(ValueError,'uncounted CFG cycle'):
            _natural_loops({0:[1,2],1:[2],2:[1,3],3:[]},0)
